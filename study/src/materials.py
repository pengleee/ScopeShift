"""Build every planned trial from the item table.

A trial is one prefix (dialogue context + target sentence + " The") whose two
scored continuations name the object in the singular or in the plural.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ITEMS = Path(__file__).resolve().parents[1] / 'materials' / 'items.csv'
STATUS_CONFIRM = 'status_confirm'
STATUS_CONFIRM_IDS = tuple(f'C{i}' for i in range(201, 401))
# Copied from status_dev120/environment.json before confirmation.
STATUS_CONFIRM_RUNTIME = {
    'server_sha256': '3806b140070f86d9fb4ab6eb90bebeda995bcba313a17590d34d3332d406e951',
    'weights_sha256': {
        'llama3': '6a0746a1ec1aef3e7ec53868f220ff6e389f6f8ef87a01d77c96807de94ca2aa',
        'qwen2.5': '2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730',
        'gemma3': '13576eb6dd8d9d04b4da04d015ff343968628d3c2984195569d9d3585651d4f1',
    },
}

QUD_CONTEXTS = ('D1', 'S1', 'D2', 'S2')
PRIOR_CONTEXTS = ('pD1', 'pS1', 'pD2', 'pS2')
EXPLICIT_CONTEXTS = ('ED', 'ES')
ALL_CONTEXTS = ('N',) + QUD_CONTEXTS + PRIOR_CONTEXTS + EXPLICIT_CONTEXTS
TARGETS = ('amb', 'same', 'diff')
# Control sentences are crossed only with the neutral and QUD contexts.
ANCHOR_CONTEXTS = ('N',) + QUD_CONTEXTS

CHAT_INSTRUCTION = ('Here is the beginning of a conversation. '
                    "Write the next sentence of Lee's reply.")


def items_path(split: str | None) -> Path:
    return ITEMS.with_name('status_confirm.csv') if split == STATUS_CONFIRM else ITEMS


def load_items(split: str | None = None) -> list[dict]:
    with items_path(split).open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    return [row for row in rows if split is None or row['split'] == split]


def trial_plan_sha256(planned: list[dict]) -> str:
    """Hash the ordered trial plan using the canonical exploratory serialization."""
    return hashlib.sha256(json.dumps(planned, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def question(kind: str, item: dict) -> str:
    """Polar question whose quantifier order is distributive (D) or object-wide (S)."""
    frames = {
        'D1': 'Did each of the {subj_pl} {verb_base} something {setting}?',
        'S1': 'Was there something that each of the {subj_pl} {verb_past} {setting}?',
        'D2': 'Did all the {subj_pl} {verb_base} anything {setting}?',
        'S2': 'Was there anything that all the {subj_pl} {verb_past} {setting}?',
    }
    return frames[kind].format(**item)


def target(kind: str, item: dict) -> str:
    frames = {
        'amb': 'Every {subj_sg} {verb_past} {article} {obj_sg}.',
        'same': 'Every {subj_sg} {verb_past} the same {obj_sg}.',
        'diff': 'Every {subj_sg} {verb_past} a different {obj_sg}.',
    }
    return frames[kind].format(**item)


def dialogue(context: str, item: dict, donor: dict) -> str:
    """Dialogue up to, but excluding, Lee's target sentence."""
    neutral = 'What happened {setting}?'.format(**item)
    if context == 'N':
        return f'Dana: {neutral}\nLee:'
    if context in QUD_CONTEXTS:
        return f'Dana: {question(context, item)}\nLee:'
    if context in PRIOR_CONTEXTS:
        # The same question form, about another event, asked and closed earlier.
        return (f'Dana: {question(context[1:], donor)}\nLee: Yes.\n'
                f'Dana: And what happened {item["setting"]}?\nLee:')
    if context == 'ES':
        return f'Dana: I heard that only one {item["obj_sg"]} was involved. {neutral}\nLee:'
    if context == 'ED':
        return f'Dana: I heard that several {item["obj_pl"]} were involved. {neutral}\nLee:'
    raise ValueError(context)


def trials(split: str) -> list[dict]:
    items = load_items(split)
    planned = []
    for index, item in enumerate(items):
        donor = items[(index + 1) % len(items)]
        for kind in TARGETS:
            for context in (ALL_CONTEXTS if kind == 'amb' else ANCHOR_CONTEXTS):
                planned.append({
                    'trial_id': f'{item["item_id"]}-{context}-{kind}',
                    'item_id': item['item_id'], 'context': context, 'target': kind,
                    'dialogue': f'{dialogue(context, item, donor)} {target(kind, item)}',
                    'continuations': {'sg': f' {item["obj_sg"]} was', 'pl': f' {item["obj_pl"]} were'},
                })
    return planned


# --- Follow-up design: question status ------------------------------------

STATUS_CORE = tuple(f'{status}{lag}{form}{w}' for status in 'LR' for lag in 'sl' for form in 'SD' for w in '12')
STATUS_CLOSED = tuple(f'{answer}{form}{w}' for w in '12' for answer, form in (('CY', 'S'), ('CN', 'S'), ('CY', 'D')))
STATUS_CONTROL = ('N', 'LsS1', 'LsD1', 'RsS1', 'RsD1')
SIDE_EXCHANGE = ('Lee: Hold on, my phone is ringing.\n'
                 'Dana: No problem, take your time.\n'
                 'Lee: Sorry about that.\n')
STATUS_TAIL = {
    'Ls': ' I would like an answer to that question, so tell me.\nLee:',
    'Rs': ' Forget that question and just tell me what happened.\nLee:',
    'Ll': '\n' + SIDE_EXCHANGE + 'Dana: So, back to my question.\nLee:',
    'Rl': '\n' + SIDE_EXCHANGE + 'Dana: So, forget my question and just tell me what happened.\nLee:',
}
CLOSING_ANSWER = {('CY', 'S'): 'Yes, there was.', ('CN', 'S'): 'No, there was not.', ('CY', 'D'): 'Yes, they did.'}
CHECK_INSTRUCTION = "Here is the beginning of a conversation. Write Lee's reply."


def status_dialogue(context: str, item: dict) -> str:
    """Dialogue of the status design up to and including the speaker label of Lee's reply."""
    if context == 'N':
        return 'Dana: What happened {setting}?\nLee:'.format(**item)
    kind, form, wording = context[:2], context[2], context[3]
    asked = f'Dana: {question(form + wording, item)}'
    if kind in STATUS_TAIL:
        return asked + STATUS_TAIL[kind]
    return f'{asked}\nSam: {CLOSING_ANSWER[kind, form]}\nDana: Lee, tell me what happened.\nLee:'


def status_trials(split: str) -> list[dict]:
    """Continuation trials and manipulation-check trials of the status design, in fixed order."""
    items = load_items(split)
    if split == STATUS_CONFIRM and tuple(row['item_id'] for row in items) != STATUS_CONFIRM_IDS:
        raise ValueError('Study 2 confirmation requires items C201–C400 in order')
    planned = []
    for item in items:
        number = {'sg': f' {item["obj_sg"]} was', 'pl': f' {item["obj_pl"]} were'}
        cells = [('amb', c) for c in ('N',) + STATUS_CORE + STATUS_CLOSED]
        cells += [(kind, c) for kind in ('same', 'diff') for c in STATUS_CONTROL]
        for kind, context in cells:
            planned.append({'trial_id': f'{item["item_id"]}-{context}-{kind}', 'item_id': item['item_id'],
                            'context': context, 'target': kind, 'kind': 'continuation',
                            'dialogue': f'{status_dialogue(context, item)} {target(kind, item)}',
                            'continuations': number})
        for context in STATUS_CORE + STATUS_CLOSED:
            planned.append({'trial_id': f'{item["item_id"]}-{context}-check', 'item_id': item['item_id'],
                            'context': context, 'target': 'check', 'kind': 'check',
                            'dialogue': status_dialogue(context, item),
                            'continuations': {'yes': ' Yes', 'no': ' No'}})
    return planned
