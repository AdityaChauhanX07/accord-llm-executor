/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * LLM-Based Template Logic Executor
 * 
 * This module replaces hand-written TypeScript logic for Accord Project
 * templates with LLM-based reasoning. The LLM reads the contract text,
 * data model, current state, and incoming request, then produces
 * structured JSON responses conforming to the Concerto schema.
 * 
 * GSoC 2026 - Accord Project - Idea #7
 */

// ─── Types ───────────────────────────────────────────────────────────

export type State = object;
export type Response = object;
export type Event = object;

export type TriggerResponse = {
    result: Response;
    state: State;
    events: Event[];
};

export type InitResponse = {
    state: State;
};

/**
 * Configuration for the LLM provider
 */
export interface LLMConfig {
    /** The LLM provider to use */
    provider: 'openai' | 'anthropic' | 'google' | 'groq';
    /** The model identifier (e.g., 'gpt-4o', 'claude-sonnet-4-20250514', 'gemini-pro') */
    model: string;
    /** API key for authentication */
    apiKey: string;
    /** Base URL override (for proxies or self-hosted models) */
    baseUrl?: string;
    /** Temperature for LLM sampling (0.0 = deterministic, 1.0 = creative) */
    temperature?: number;
    /** Maximum tokens for LLM response */
    maxTokens?: number;
    /** Number of retry attempts on failure */
    maxRetries?: number;
}

/**
 * Context provided to the LLM for reasoning about a contract
 */
export interface ContractContext {
    /** The natural language contract/clause text */
    contractText: string;
    /** The Concerto model definition (.cto) */
    modelDefinition: string;
    /** The agreed contract data (TemplateModel instance as JSON) */
    data: object;
}

// ─── Prompt Builder ──────────────────────────────────────────────────

/**
 * Builds structured prompts for the LLM to reason about contract logic.
 */
class PromptBuilder {

    /**
     * Build the system prompt that instructs the LLM on its role
     */
    static buildSystemPrompt(): string {
        return `You are a Smart Legal Contract Executor for the Accord Project.

Your role is to evaluate contract logic by reading the contract text, understanding the agreed terms (data), and processing incoming requests to produce structured responses.

CRITICAL RULES:
1. You MUST respond with ONLY valid JSON. No markdown, no explanations, no code fences.
2. Your response MUST conform exactly to the schema types defined in the Concerto model.
3. Every object MUST include the correct "$class" field matching its Concerto type.
4. Every transaction object MUST include a "$timestamp" field with an ISO 8601 date string.
5. State objects MUST include a "$identifier" field.
6. Apply the contract terms EXACTLY as written. Do not add terms that are not in the contract.
7. Perform calculations precisely — this is a legal contract, accuracy is paramount.
8. If the contract text describes conditions (e.g., "if the delay is more than X days"), evaluate them against the request data.

You reason about contracts the way a careful lawyer would, but you output structured data like a programmer.`;
    }

    /**
     * Build the prompt for a "trigger" operation
     */
    static buildTriggerPrompt(
        context: ContractContext,
        request: object,
        state: object
    ): string {
        return `TASK: Execute the contract logic by processing the incoming request.

== CONTRACT TEXT ==
${context.contractText}

== DATA MODEL (Concerto) ==
${context.modelDefinition}

== AGREED CONTRACT DATA ==
${JSON.stringify(context.data, null, 2)}

== CURRENT STATE ==
${JSON.stringify(state, null, 2)}

== INCOMING REQUEST ==
${JSON.stringify(request, null, 2)}

== INSTRUCTIONS ==
Read the contract text carefully. Using the agreed contract data and the incoming request, determine:
1. The RESPONSE: What is the outcome? (e.g., penalty amount, whether buyer may terminate)
2. The NEW STATE: How should the contract state be updated?
3. Any EVENTS: What events should be emitted?

Respond with ONLY a JSON object in this exact structure:
{
  "result": { <response fields matching the Response type in the model, including "$class" and "$timestamp"> },
  "state": { <updated state fields matching the State type in the model, including "$class" and "$identifier"> },
  "events": [ <array of event objects matching Event types in the model, each with "$class" and "$timestamp"> ]
}`;
    }

    /**
     * Build the prompt for an "init" operation
     */
    static buildInitPrompt(context: ContractContext): string {
        return `TASK: Initialize the contract state.

== CONTRACT TEXT ==
${context.contractText}

== DATA MODEL (Concerto) ==
${context.modelDefinition}

== AGREED CONTRACT DATA ==
${JSON.stringify(context.data, null, 2)}

== INSTRUCTIONS ==
Based on the data model, create the initial state for this contract.
Look at the State-related types in the model and create a properly initialized state object.
All counters should start at 0, all flags at false, etc.

Respond with ONLY a JSON object in this exact structure:
{
  "state": { <initial state fields matching the State type in the model, including "$class" and "$identifier"> }
}

Use the "$identifier" from the contract data for the state's "$identifier".`;
    }
}

// ─── LLM Provider Abstraction ────────────────────────────────────────

/**
 * Abstract interface for calling LLM APIs
 */
interface LLMProvider {
    complete(systemPrompt: string, userPrompt: string): Promise<string>;
}

/**
 * OpenAI-compatible provider (works with OpenAI, Azure OpenAI, etc.)
 */
class OpenAIProvider implements LLMProvider {
    private config: LLMConfig;

    constructor(config: LLMConfig) {
        this.config = config;
    }

    async complete(systemPrompt: string, userPrompt: string): Promise<string> {
        const baseUrl = this.config.baseUrl || 'https://api.openai.com/v1';
        const response = await fetch(`${baseUrl}/chat/completions`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${this.config.apiKey}`,
            },
            body: JSON.stringify({
                model: this.config.model,
                temperature: this.config.temperature ?? 0.0,
                max_tokens: this.config.maxTokens ?? 2000,
                response_format: { type: 'json_object' },
                messages: [
                    { role: 'system', content: systemPrompt },
                    { role: 'user', content: userPrompt },
                ],
            }),
        });

        if (!response.ok) {
            const error = await response.text();
            throw new Error(`OpenAI API error (${response.status}): ${error}`);
        }

        const data = await response.json();
        return data.choices[0].message.content;
    }
}

/**
 * Anthropic Claude provider
 */
class AnthropicProvider implements LLMProvider {
    private config: LLMConfig;

    constructor(config: LLMConfig) {
        this.config = config;
    }

    async complete(systemPrompt: string, userPrompt: string): Promise<string> {
        const baseUrl = this.config.baseUrl || 'https://api.anthropic.com/v1';
        const response = await fetch(`${baseUrl}/messages`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'x-api-key': this.config.apiKey,
                'anthropic-version': '2023-06-01',
            },
            body: JSON.stringify({
                model: this.config.model,
                max_tokens: this.config.maxTokens ?? 2000,
                temperature: this.config.temperature ?? 0.0,
                system: systemPrompt,
                messages: [
                    { role: 'user', content: userPrompt },
                ],
            }),
        });

        if (!response.ok) {
            const error = await response.text();
            throw new Error(`Anthropic API error (${response.status}): ${error}`);
        }

        const data = await response.json();
        return data.content[0].text;
    }
}

/**
 * Google Gemini provider
 */
class GoogleProvider implements LLMProvider {
    private config: LLMConfig;

    constructor(config: LLMConfig) {
        this.config = config;
    }

    async complete(systemPrompt: string, userPrompt: string): Promise<string> {
        const baseUrl = this.config.baseUrl || 'https://generativelanguage.googleapis.com/v1beta';
        const response = await fetch(
            `${baseUrl}/models/${this.config.model}:generateContent?key=${this.config.apiKey}`,
            {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    systemInstruction: { parts: [{ text: systemPrompt }] },
                    contents: [{ parts: [{ text: userPrompt }] }],
                    generationConfig: {
                        temperature: this.config.temperature ?? 0.0,
                        maxOutputTokens: this.config.maxTokens ?? 2000,
                        responseMimeType: 'application/json',
                    },
                }),
            }
        );

        if (!response.ok) {
            const error = await response.text();
            throw new Error(`Google API error (${response.status}): ${error}`);
        }

        const data = await response.json();
        return data.candidates[0].content.parts[0].text;
    }
}

/**
 * Groq provider (OpenAI-compatible API)
 */
class GroqProvider implements LLMProvider {
    private config: LLMConfig;

    constructor(config: LLMConfig) {
        this.config = config;
    }

    async complete(systemPrompt: string, userPrompt: string): Promise<string> {
        const baseUrl = this.config.baseUrl || 'https://api.groq.com/openai/v1';
        const response = await fetch(`${baseUrl}/chat/completions`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${this.config.apiKey}`,
            },
            body: JSON.stringify({
                model: this.config.model,
                temperature: this.config.temperature ?? 0.0,
                max_tokens: this.config.maxTokens ?? 2000,
                response_format: { type: 'json_object' },
                messages: [
                    { role: 'system', content: systemPrompt },
                    { role: 'user', content: userPrompt },
                ],
            }),
        });

        if (!response.ok) {
            const error = await response.text();
            throw new Error(`Groq API error (${response.status}): ${error}`);
        }

        const data = await response.json();
        return data.choices[0].message.content;
    }
}

// ─── Provider Factory ────────────────────────────────────────────────

function createProvider(config: LLMConfig): LLMProvider {
    switch (config.provider) {
        case 'openai':
            return new OpenAIProvider(config);
        case 'anthropic':
            return new AnthropicProvider(config);
        case 'google':
            return new GoogleProvider(config);
        case 'groq':
            return new GroqProvider(config);
        default:
            throw new Error(`Unsupported LLM provider: ${config.provider}`);
    }
}

// ─── Response Validation ─────────────────────────────────────────────

/**
 * Validates and cleans an LLM response to ensure it conforms to expectations.
 */
function parseAndValidateResponse<T>(raw: string, operation: 'trigger' | 'init'): T {
    // Strip any markdown code fences the LLM might have added
    let cleaned = raw.trim();
    if (cleaned.startsWith('```')) {
        cleaned = cleaned.replace(/^```(?:json)?\s*/, '').replace(/\s*```$/, '');
    }

    let parsed: any;
    try {
        parsed = JSON.parse(cleaned);
    } catch (err) {
        throw new Error(
            `LLM returned invalid JSON. Raw response:\n${raw}\nParse error: ${(err as Error).message}`
        );
    }

    if (operation === 'trigger') {
        if (!parsed.result) {
            throw new Error('LLM trigger response missing "result" field');
        }
        if (!parsed.result.$class) {
            throw new Error('LLM trigger response result missing "$class" field');
        }
        // Ensure state and events exist (even if empty)
        if (!parsed.state) {
            parsed.state = {};
        }
        if (!parsed.events) {
            parsed.events = [];
        }
    } else if (operation === 'init') {
        if (!parsed.state) {
            throw new Error('LLM init response missing "state" field');
        }
    }

    return parsed as T;
}

// ─── Main Executor ───────────────────────────────────────────────────

/**
 * LLM-based executor for Accord Project template logic.
 *
 * Replaces hand-written TypeScript logic by delegating contract
 * reasoning to a Large Language Model.
 */
export class LLMExecutor {
    private config: LLMConfig;
    private provider: LLMProvider;

    constructor(config: LLMConfig) {
        this.config = config;
        this.provider = createProvider(config);
    }

    /**
     * Execute a trigger operation — process an incoming request against the contract.
     *
     * @param context - The contract text, model, and agreed data
     * @param request - The incoming request/event (JSON)
     * @param state - The current contract state (JSON)
     * @returns TriggerResponse with result, updated state, and events
     */
    async trigger(
        context: ContractContext,
        request: object,
        state: object = {}
    ): Promise<TriggerResponse> {
        const systemPrompt = PromptBuilder.buildSystemPrompt();
        const userPrompt = PromptBuilder.buildTriggerPrompt(context, request, state);

        const maxRetries = this.config.maxRetries ?? 2;
        let lastError: Error | null = null;

        for (let attempt = 0; attempt <= maxRetries; attempt++) {
            try {
                const rawResponse = await this.provider.complete(systemPrompt, userPrompt);
                return parseAndValidateResponse<TriggerResponse>(rawResponse, 'trigger');
            } catch (err) {
                lastError = err as Error;
                if (attempt < maxRetries) {
                    console.warn(
                        `LLM trigger attempt ${attempt + 1} failed, retrying: ${lastError.message}`
                    );
                }
            }
        }

        throw new Error(
            `LLM trigger failed after ${maxRetries + 1} attempts. Last error: ${lastError?.message}`
        );
    }

    /**
     * Execute an init operation — create the initial state for a contract.
     *
     * @param context - The contract text, model, and agreed data
     * @returns InitResponse with the initial state
     */
    async init(context: ContractContext): Promise<InitResponse> {
        const systemPrompt = PromptBuilder.buildSystemPrompt();
        const userPrompt = PromptBuilder.buildInitPrompt(context);

        const maxRetries = this.config.maxRetries ?? 2;
        let lastError: Error | null = null;

        for (let attempt = 0; attempt <= maxRetries; attempt++) {
            try {
                const rawResponse = await this.provider.complete(systemPrompt, userPrompt);
                return parseAndValidateResponse<InitResponse>(rawResponse, 'init');
            } catch (err) {
                lastError = err as Error;
                if (attempt < maxRetries) {
                    console.warn(
                        `LLM init attempt ${attempt + 1} failed, retrying: ${lastError.message}`
                    );
                }
            }
        }

        throw new Error(
            `LLM init failed after ${maxRetries + 1} attempts. Last error: ${lastError?.message}`
        );
    }
}
