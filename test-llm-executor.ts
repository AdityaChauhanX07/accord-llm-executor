/**
 * Standalone test for the LLM-based Template Logic Executor
 * 
 * This demonstrates the executor using the Late Delivery and Penalty template
 * from the Accord Project demo-template repository.
 * 
 * To run: npx tsx test-llm-executor.ts
 * Requires: OPENAI_API_KEY or ANTHROPIC_API_KEY environment variable
 */

import { LLMExecutor, ContractContext, LLMConfig } from './LLMExecutor';

// ─── Template Artifacts (from demo-template) ─────────────────────────

const CONTRACT_TEXT = `Late Delivery and Penalty
----
In case of delayed delivery, except for Force Majeure cases, the Seller shall pay to the Buyer for every 2 days of delay penalty amounting to 10.5% of the total value of the Equipment whose delivery has been delayed.

1. Any fractional part of a days is to be considered a full days.
2. The total amount of penalty shall not however, exceed 55% of the total value of the Equipment involved in late delivery.
3. If the delay is more than 15 days, the Buyer is entitled to terminate this Contract.`;

const MODEL_DEFINITION = `namespace io.clause.latedeliveryandpenalty@0.1.0

import org.accordproject.time@0.3.0.{Duration, TemporalUnit}
import org.accordproject.contract@0.2.0.Clause
import org.accordproject.runtime@0.2.0.{Request,Response}

@template
asset TemplateModel extends Clause {
  o Boolean forceMajeure
  o Duration penaltyDuration
  o Double penaltyPercentage
  o Double capPercentage
  o Duration termination
  o TemporalUnit fractionalPart
}

transaction LateDeliveryAndPenaltyRequest extends Request {
  o Boolean forceMajeure
  o DateTime agreedDelivery
  o DateTime deliveredAt optional
  o Double goodsValue
}

transaction LateDeliveryAndPenaltyResponse extends Response {
  o Double penalty
  o Boolean buyerMayTerminate
}

event LateDeliveryAndPenaltyEvent {
  o Boolean penaltyCalculated
}

concept LateDeliveryAndPenaltyState identified {
  o Integer count
}`;

const TEMPLATE_DATA = {
    "$class": "io.clause.latedeliveryandpenalty@0.1.0.TemplateModel",
    "forceMajeure": true,
    "penaltyDuration": {
        "$class": "org.accordproject.time@0.3.0.Duration",
        "amount": 2,
        "unit": "days"
    },
    "penaltyPercentage": 10.5,
    "capPercentage": 55,
    "termination": {
        "$class": "org.accordproject.time@0.3.0.Duration",
        "amount": 15,
        "unit": "days"
    },
    "fractionalPart": "days",
    "clauseId": "c88e5ed7-c3e0-4249-a99c-ce9278684ac8",
    "$identifier": "c88e5ed7-c3e0-4249-a99c-ce9278684ac8"
};

const REQUEST = {
    "$class": "io.clause.latedeliveryandpenalty@0.1.0.LateDeliveryAndPenaltyRequest",
    "forceMajeure": false,
    "agreedDelivery": "2026-03-01T00:00:00.000Z",
    "deliveredAt": "2026-03-25T00:00:00.000Z",
    "goodsValue": 200.00
};

// ─── Expected Output (from TypeScript logic) ─────────────────────────
// The TypeScript logic calculates: penalty = penaltyPercentage * (goodsValue * 2.5)
// = 10.5 * (200 * 2.5) = 10.5 * 500 = 5250
// Note: the demo logic uses a calc() function that multiplies by 2.5
// The LLM won't know about this arbitrary calc() function — it will
// reason from the CONTRACT TEXT instead, which says "10.5% of the 
// total value of the Equipment" per penalty period.
// 
// From the contract text, the natural interpretation would be:
// - Delivery was 24 days late (March 1 → March 25)
// - Penalty period is every 2 days = 12 penalty periods
// - Penalty per period = 10.5% of goodsValue = 10.5% × 200 = 21
// - Total penalty = 12 × 21 = 252
// - Cap = 55% of 200 = 110, so capped penalty = 110
// - Delay > 15 days → buyer may terminate
//
// This demonstrates the KEY INSIGHT: the LLM reasons from legal text,
// not from arbitrary TypeScript. The results may differ from the TS logic
// because the TS logic has a hardcoded calc() function that doesn't
// match the contract text.

// ─── Test Runner ─────────────────────────────────────────────────────

function getConfig(): LLMConfig {
    // Try Groq first (free + fast), then Google, OpenAI, Anthropic
    if (process.env.GROQ_API_KEY) {
        return {
            provider: 'groq',
            model: 'llama-3.3-70b-versatile',
            apiKey: process.env.GROQ_API_KEY,
            temperature: 0.0,
            maxRetries: 2,
        };
    }
    if (process.env.GOOGLE_API_KEY) {
        return {
            provider: 'google',
            model: 'gemini-2.0-flash',
            apiKey: process.env.GOOGLE_API_KEY,
            temperature: 0.0,
            maxRetries: 2,
        };
    }
    if (process.env.OPENAI_API_KEY) {
        return {
            provider: 'openai',
            model: 'gpt-4o',
            apiKey: process.env.OPENAI_API_KEY,
            temperature: 0.0,
            maxRetries: 2,
        };
    }
    if (process.env.ANTHROPIC_API_KEY) {
        return {
            provider: 'anthropic',
            model: 'claude-sonnet-4-20250514',
            apiKey: process.env.ANTHROPIC_API_KEY,
            temperature: 0.0,
            maxRetries: 2,
        };
    }
    throw new Error(
        'No API key found. Set GROQ_API_KEY, GOOGLE_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY.'
    );
}

async function main() {
    const config = getConfig();
    console.log(`Using LLM provider: ${config.provider} (${config.model})\n`);

    const executor = new LLMExecutor(config);

    const context: ContractContext = {
        contractText: CONTRACT_TEXT,
        modelDefinition: MODEL_DEFINITION,
        data: TEMPLATE_DATA,
    };

    // ── Test 1: Init ──
    console.log('═══ TEST 1: Init ═══');
    console.log('Asking LLM to create initial contract state...\n');

    try {
        const initResponse = await executor.init(context);
        console.log('Init Response:');
        console.log(JSON.stringify(initResponse, null, 2));
        console.log();
    } catch (err) {
        console.error('Init failed:', (err as Error).message);
    }

    // ── Test 2: Trigger ──
    console.log('═══ TEST 2: Trigger ═══');
    console.log('Sending late delivery request to LLM executor...\n');
    console.log('Request:', JSON.stringify(REQUEST, null, 2));
    console.log();

    const state = {
        "$class": "io.clause.latedeliveryandpenalty@0.1.0.LateDeliveryAndPenaltyState",
        "$identifier": "c88e5ed7-c3e0-4249-a99c-ce9278684ac8",
        "count": 0,
    };

    try {
        const triggerResponse = await executor.trigger(context, REQUEST, state);
        console.log('Trigger Response:');
        console.log(JSON.stringify(triggerResponse, null, 2));
        console.log();

        // ── Validation ──
        console.log('═══ VALIDATION ═══');
        const result = triggerResponse.result as any;

        if (result.$class === 'io.clause.latedeliveryandpenalty@0.1.0.LateDeliveryAndPenaltyResponse') {
            console.log('✓ $class is correct');
        } else {
            console.log('✗ $class is wrong:', result.$class);
        }

        if (typeof result.penalty === 'number' && result.penalty > 0) {
            console.log(`✓ penalty is a positive number: ${result.penalty}`);
        } else {
            console.log('✗ penalty is invalid:', result.penalty);
        }

        if (typeof result.buyerMayTerminate === 'boolean') {
            console.log(`✓ buyerMayTerminate is boolean: ${result.buyerMayTerminate}`);
        } else {
            console.log('✗ buyerMayTerminate is invalid:', result.buyerMayTerminate);
        }

        const newState = triggerResponse.state as any;
        if (newState.count === 1) {
            console.log('✓ state.count incremented to 1');
        } else {
            console.log(`⚠ state.count is ${newState.count} (expected 1)`);
        }

        if (triggerResponse.events && triggerResponse.events.length > 0) {
            console.log(`✓ ${triggerResponse.events.length} event(s) emitted`);
        } else {
            console.log('⚠ no events emitted');
        }

        // Check if buyer should be able to terminate (delay > 15 days, March 1 → March 25 = 24 days)
        if (result.buyerMayTerminate === true) {
            console.log('✓ Correctly determined buyer may terminate (24 day delay > 15 day threshold)');
        }

    } catch (err) {
        console.error('Trigger failed:', (err as Error).message);
    }
}

main().catch(console.error);
