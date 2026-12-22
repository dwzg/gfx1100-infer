#!/usr/bin/env python3
"""Checks the reply parser: generated text -> reasoning, text and tool-call blocks.

Each reply is fed to the parser in pieces of several sizes (down to single bytes, so markers and
multi-byte characters get split everywhere) and must always produce the same blocks, a stream of
events that adds up to those blocks, and - parsed and written back - the text it started as.

    tests/test_reply.py <gfxi> <model with <function=...> tool calls> [<model with JSON tool calls> [<Inkling model>]] [--qwen4 <Qwen 4 model>]
                        [--mistral <Mistral 5 Nano model>] [--muse <Muse Glimmer model>]
"""
import json, os, subprocess, sys, tempfile

TOOLS = [
    {'name': 'Read', 'description': 'Read a file', 'input_schema': {'type': 'object', 'properties': {'file_path': {'type': 'string'}, 'limit': {'type': 'integer'}}}},
    {'name': 'Edit', 'description': 'Edit a file', 'input_schema': {'type': 'object', 'properties': {
        'file_path': {'type': 'string'}, 'edits': {'type': 'array'}, 'replace_all': {'type': 'boolean'}, 'new_string': {'type': 'string'}}}},
]
CALL = '<tool_call>\n<function=Read>\n<parameter=file_path>\n/src/main.cpp\n</parameter>\n<parameter=limit>\n40\n</parameter>\n</function>\n</tool_call>'
CODE = 'int main() {\n    puts("<|im_end|> 123");\n    return 0;\n}\n'
XML = [
    # name, reply text, flags, expected blocks (type, value), text the reply is written back as (None: same)
    ('reasoning, text, call', 'Let me think.\n</think>\n\nI will read it.\n\n' + CALL, ['--reasoning'],
     [('thinking', 'Let me think.'), ('text', 'I will read it.'), ('tool_use', ('Read', {'file_path': '/src/main.cpp', 'limit': 40}))], '<think>\n{}'),
    ('answer only', '\n\nPlain answer — with “quotes” and 你好.\n', [], [('text', 'Plain answer — with “quotes” and 你好.')], None),
    ('two calls, typed arguments', 'Fixing.\n\n' + CALL + '\n<tool_call>\n<function=Edit>\n<parameter=file_path>\n/a b.c\n</parameter>\n<parameter=edits>\n[{"old": "x", "new": "y"}]\n</parameter>\n'
     '<parameter=replace_all>\ntrue\n</parameter>\n<parameter=new_string>\n' + CODE + '\n</parameter>\n</function>\n</tool_call>', [],
     [('text', 'Fixing.'), ('tool_use', ('Read', {'file_path': '/src/main.cpp', 'limit': 40})),
      ('tool_use', ('Edit', {'file_path': '/a b.c', 'edits': [{'old': 'x', 'new': 'y'}], 'replace_all': True, 'new_string': CODE}))], None),
    ('string argument that looks like JSON', '<tool_call>\n<function=Edit>\n<parameter=new_string>\n{"a": 1}\n</parameter>\n</function>\n</tool_call>', [],
     [('tool_use', ('Edit', {'new_string': '{"a": 1}'}))], None),
    ('call without its wrapper', 'Reading.\n<function=Read>\n<parameter=file_path>\n/x\n</parameter>\n</function>', [],
     [('text', 'Reading.'), ('tool_use', ('Read', {'file_path': '/x'}))], False),
    ('the notation mentioned in text', 'Calls look like <function=Read> here.\n<function=nothing_real>\nand so on', [],
     [('text', 'Calls look like <function=Read> here.\n<function=nothing_real>\nand so on')], None),
    ('reasoning never closed', 'Still thinking', ['--reasoning'], [('thinking', 'Still thinking')], False),
    ('call during reasoning', 'I need the file.\n' + CALL, ['--reasoning'], [('thinking', 'I need the file.'), ('tool_use', ('Read', {'file_path': '/src/main.cpp', 'limit': 40}))], False),
    ('cut off inside an argument', 'Go.\n\n<tool_call>\n<function=Edit>\n<parameter=file_path>\n/a\n</parameter>\n<parameter=new_string>\nint ma', ['--cut'],
     [('text', 'Go.'), ('tool_use', ('Edit', {'file_path': '/a'}))], False),
    ('turn ended inside an argument', '<tool_call>\n<function=Edit>\n<parameter=new_string>\nint x;', [], [('tool_use', ('Edit', {'new_string': 'int x;'}))], False),
]
JSON_STYLE = [
    ('reasoning, text, call', '<think>\nhmm\n</think>\n\nOK.\n<tool_call>\n{"name": "Read", "arguments": {"file_path": "/x", "limit": 3}}\n</tool_call>', [],
     [('thinking', 'hmm'), ('text', 'OK.'), ('tool_use', ('Read', {'file_path': '/x', 'limit': 3}))], None),
    ('not a call after all', 'See <tool_call>this</tool_call> tag', [], [('text', 'See <tool_call>this</tool_call> tag')], None),
]
INK_CALL = '<|message_model|>Read<|content_invoke_tool_json|>{"name":"Read","args":{"file_path":"/src/main.cpp","limit":40}}<|end_message|>'
INKLING = [
    ('reasoning, text, call', '<|message_model|><|content_thinking|>Let me think.<|end_message|><|message_model|><|content_text|>I will read it.<|end_message|>' + INK_CALL, [],
     [('thinking', 'Let me think.'), ('text', 'I will read it.'), ('tool_use', ('Read', {'file_path': '/src/main.cpp', 'limit': 40}))], '{}<|content_model_end_sampling|>'),
    ('answer only', '<|message_model|><|content_text|>Plain answer — with “quotes” and 你好.<|end_message|>', [], [('text', 'Plain answer — with “quotes” and 你好.')], '{}<|content_model_end_sampling|>'),
    ('two calls', INK_CALL + '<|message_model|>Edit<|content_invoke_tool_json|>{"name":"Edit","args":{"edits":[{"old":"x","new":"y"}],"file_path":"/a b.c","new_string":"int x;\\n","replace_all":true}}<|end_message|>', [],
     [('tool_use', ('Read', {'file_path': '/src/main.cpp', 'limit': 40})),
      ('tool_use', ('Edit', {'edits': [{'old': 'x', 'new': 'y'}], 'file_path': '/a b.c', 'new_string': 'int x;\n', 'replace_all': True}))], '{}<|content_model_end_sampling|>'),
    ('cut off inside the text', '<|message_model|><|content_thinking|>Hm.<|end_message|><|message_model|><|content_text|>The answer is', ['--cut'], [('thinking', 'Hm.'), ('text', 'The answer is')], False),
    ('cut off inside a call', '<|message_model|><|content_text|>Go.<|end_message|><|message_model|>Read<|content_invoke_tool_json|>{"name":"Read","args":{"file_pa', ['--cut'],
     [('text', 'Go.'), ('text', '{"name":"Read","args":{"file_pa')], False),
]

# Qwen 4 writes <think>reasoning</think>text<tool_call>... without line breaks between them.
CALL2 = '<tool_call>\n<function=Edit>\n<parameter=file_path>\n/a\n</parameter>\n<parameter=replace_all>\nfalse\n</parameter>\n</function>\n</tool_call>'
QWEN4 = [
    ('reasoning, text, call', 'Let me think.</think>I will read it.' + CALL, ['--reasoning'],
     [('thinking', 'Let me think.'), ('text', 'I will read it.'), ('tool_use', ('Read', {'file_path': '/src/main.cpp', 'limit': 40}))], '<think>{}'),
    ('answer only, reasoning off', 'Plain answer — with “quotes” and 你好.', [], [('text', 'Plain answer — with “quotes” and 你好.')], '<think></think>{}'),
    ('reasoning with line breaks around it', '\nHmm.\n</think>\n\nAnswer.', ['--reasoning'], [('thinking', 'Hmm.'), ('text', 'Answer.')], '<think>Hmm.</think>Answer.'),
    ('a call right after the reasoning', 'I need the file.</think>' + CALL, ['--reasoning'],
     [('thinking', 'I need the file.'), ('tool_use', ('Read', {'file_path': '/src/main.cpp', 'limit': 40}))], '<think>{}'),
    ('two calls back to back', 'Fixing.' + CALL + CALL2, [],
     [('text', 'Fixing.'), ('tool_use', ('Read', {'file_path': '/src/main.cpp', 'limit': 40})), ('tool_use', ('Edit', {'file_path': '/a', 'replace_all': False}))],
     '<think></think>{}'),
]

# Mistral 5 Nano: [THINK]reasoning[/THINK]text[TOOL_CALLS]name[ARGS]{json}..., control tokens all.
M_CALL = '[TOOL_CALLS]Read[ARGS]{"file_path": "/src/main.cpp", "limit": 40}'
MISTRAL = [
    ('reasoning, text, call', '[THINK]Let me think.[/THINK]I will read it.' + M_CALL, [],
     [('thinking', 'Let me think.'), ('text', 'I will read it.'), ('tool_use', ('Read', {'file_path': '/src/main.cpp', 'limit': 40}))], '{}</s>'),
    ('answer only', 'Plain answer — with “quotes” and 你好.', [], [('text', 'Plain answer — with “quotes” and 你好.')], '{}</s>'),
    ('two calls, nested JSON with brackets in strings', 'Fixing.' + M_CALL + '[TOOL_CALLS]Edit[ARGS]{"file_path": "/a b.c", "edits": [{"old": "x}", "new": "{y"}], "replace_all": true}', [],
     [('text', 'Fixing.'), ('tool_use', ('Read', {'file_path': '/src/main.cpp', 'limit': 40})),
      ('tool_use', ('Edit', {'file_path': '/a b.c', 'edits': [{'old': 'x}', 'new': '{y'}], 'replace_all': True}))], '{}</s>'),
    ('reasoning never closed', '[THINK]Still thinking', [], [('thinking', 'Still thinking')], False),
    ('cut off inside a call', 'Go.[TOOL_CALLS]Read[ARGS]{"file_pa', ['--cut'], [('text', 'Go.'), ('tool_use', ('Read', {}))], False),
]

# Muse Glimmer: messages [<|start|>assistant] to=recipient<|message|>...<|eom|>, a call an <atem:function_calls> block.
U_CALL = (' to=Read<|message|><atem:function_calls>\n<atem:invoke name="Read">\n<atem:parameter name="file_path">/src/main.cpp</atem:parameter>\n'
          '<atem:parameter name="limit">40</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
U_EDIT = ('<|start|>assistant to=Edit<|message|><atem:function_calls>\n<atem:invoke name="Edit">\n<atem:parameter name="file_path">/a b.c</atem:parameter>\n'
          '<atem:parameter name="edits">[{"old": "x", "new": "y"}]</atem:parameter>\n<atem:parameter name="replace_all">true</atem:parameter>\n'
          '<atem:parameter name="new_string">' + CODE + '</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')


def literal(text):
    return text.replace('{', '{{').replace('}', '}}')


MUSE = [
    ('reasoning, text, call', ' to=self<|message|>Let me think.<|eom|><|start|>assistant to=commentary<|message|>I will read it.<|eom|><|start|>assistant' + U_CALL, [],
     [('thinking', 'Let me think.'), ('text', 'I will read it.'), ('tool_use', ('Read', {'file_path': '/src/main.cpp', 'limit': 40}))],
     literal(' to=self<|message|>Let me think.<|eom|><|start|>assistant to=commentary<|message|>I will read it.<|eom|><|start|>assistant' + U_CALL + '<|eot|>')),
    ('answer only', ' to=user<|message|>Plain answer — with “quotes” and 你好.', [], [('text', 'Plain answer — with “quotes” and 你好.')],
     ' to=user<|message|>Plain answer — with “quotes” and 你好.<|eot|>'),
    ('two calls, typed arguments, special tokens in a value', ' to=commentary<|message|>Fixing.<|eom|><|start|>assistant' + U_CALL + '<|eom|>' + U_EDIT, [],
     [('text', 'Fixing.'), ('tool_use', ('Read', {'file_path': '/src/main.cpp', 'limit': 40})),
      ('tool_use', ('Edit', {'file_path': '/a b.c', 'edits': [{'old': 'x', 'new': 'y'}], 'replace_all': True, 'new_string': CODE}))], False),
    ('reasoning never closed', ' to=self<|message|>Still thinking', [], [('thinking', 'Still thinking')], False),
    ('cut off inside a call', ' to=commentary<|message|>Go.<|eom|><|start|>assistant to=Read<|message|><atem:function_calls>\n<atem:invoke name="Read">\n'
     '<atem:parameter name="file_pa', ['--cut'], [('text', 'Go.'), ('tool_use', ('Read', {}))], False),
    ('no header', 'Just text.', [], [('text', 'Just text.')], False),
    ('a value that contains the tags of a call', ' to=Edit<|message|><atem:function_calls>\n<atem:invoke name="Edit">\n<atem:parameter name="new_string">a</atem:invoke>\n'
     '<atem:parameter name="x">b\n</atem:function_calls></atem:parameter>\n<atem:parameter name="replace_all">false</atem:parameter>\n</atem:invoke>\n</atem:function_calls>', [],
     [('tool_use', ('Edit', {'new_string': 'a</atem:invoke>\n<atem:parameter name="x">b\n</atem:function_calls>', 'replace_all': False}))], False),
    ('a value that contains its own closing tag', ' to=Edit<|message|><atem:function_calls>\n<atem:invoke name="Edit">\n<atem:parameter name="new_string">["</atem:parameter>"]\n</atem:parameter>\n'
     '<atem:parameter name="replace_all">true</atem:parameter>\n</atem:invoke>\n</atem:function_calls>', [],
     [('tool_use', ('Edit', {'new_string': '["</atem:parameter>"]\n', 'replace_all': True}))], False),
    ('cut off inside a header', ' to=self<|message|>Hm.<|eom|><|start|>assistant to=us', ['--cut'], [('thinking', 'Hm.')], False),
]


def run(gfxi, model, req, text, flags, chunk):
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f: json.dump(req, f)
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8', newline='') as t: t.write(text)
    out = subprocess.run([gfxi, 'parse-reply', model, f.name, t.name, '--chunk', str(chunk)] + flags, capture_output=True)
    os.unlink(f.name); os.unlink(t.name)
    if out.returncode != 0: raise RuntimeError(out.stderr.decode())
    return json.loads(out.stdout.decode('utf-8'))


def check(gfxi, model, cases, opening=''):
    failed = 0
    for name, text, flags, want, back in cases:
        for chunk in (1, 2, 3, 7, 64, 100000):
            r = run(gfxi, model, {'tools': TOOLS}, text, flags, chunk)
            got = [(b['type'], b.get('thinking') if b['type'] == 'thinking' else b.get('text') if b['type'] == 'text' else (b['name'], b['input'])) for b in r['blocks']]
            problems = []
            if got != want: problems.append(f'blocks {got!r}, expected {want!r}')
            # The events must add up to the blocks.
            built, cur = [], None
            for e in r['events']:
                kind = e['event']
                if kind.endswith('_start'): cur = [kind[:-6], e['text'] if kind == 'tool_start' else '', '']
                elif kind == 'stop': built.append(cur); cur = None
                elif kind == 'tool_delta': cur[2] += e['text']
                else: cur[1] += e['text']
            if cur is not None: problems.append('a block was never closed')
            for (kind, a, js), (wk, wv) in zip(built, want):
                if kind == 'tool':
                    if '--cut' in flags and wk == 'tool_use' and (kind, a) == ('tool', wv[0]):
                        try: json.loads(js); problems.append('input of a cut-off call is complete JSON')
                        except ValueError: pass
                    elif (a, json.loads(js)) != wv: problems.append(f'streamed call {a} {js!r}')
                elif a != wv: problems.append(f'streamed {kind} {a!r}')
            if len(built) != len(want): problems.append(f'{len(built)} streamed blocks')
            if back is not False:
                expect = (back or '{}').format(text.strip())
                if r['body'] != expect and r['body'] != '<think>\n\n</think>\n\n' + expect: problems.append(f'written back as {r["body"]!r}')
            if problems:
                failed += 1
                print(f'FAIL {name} (pieces of {chunk}): ' + '; '.join(problems))
                break
    # Stop sequences end the text.
    r = run(gfxi, model, {'tools': TOOLS, 'stop_sequences': ['###', 'END']}, opening + 'one two ##three END four', [], 2)
    if not r['stopped'] or r['blocks'] != [{'type': 'text', 'text': 'one two ##three'}]: failed += 1; print('FAIL stop sequence:', r['blocks'])
    return failed, len(cases) + 1


def main():
    args = sys.argv[1:]
    qwen4 = None
    if '--qwen4' in args:
        k = args.index('--qwen4')
        qwen4 = args[k + 1]
        del args[k:k + 2]
    mistral = None
    if '--mistral' in args:
        k = args.index('--mistral')
        mistral = args[k + 1]
        del args[k:k + 2]
    muse = None
    if '--muse' in args:
        k = args.index('--muse')
        muse = args[k + 1]
        del args[k:k + 2]
    gfxi = args[0]
    failed = total = 0
    if len(args) > 1:
        f, t = check(gfxi, args[1], XML); failed += f; total += t
    if len(args) > 2:
        f, t = check(gfxi, args[2], JSON_STYLE); failed += f; total += t
    if len(args) > 3:
        f, t = check(gfxi, args[3], INKLING, '<|message_model|><|content_text|>'); failed += f; total += t
    if qwen4:
        f, t = check(gfxi, qwen4, QWEN4); failed += f; total += t
    if mistral:
        f, t = check(gfxi, mistral, MISTRAL); failed += f; total += t
    if muse:
        f, t = check(gfxi, muse, MUSE, ' to=user<|message|>'); failed += f; total += t
    print(f'{total - failed}/{total} reply cases passed')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
