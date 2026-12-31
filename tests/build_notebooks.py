"""Generate the Kaggle notebooks from the tested scripts: python tests/build_notebooks.py"""
import json

W, R = "/kaggle/working", "/kaggle/working/repo"


def nb(name, cells, gpu):
    c = [{"cell_type": k, "id": f"c{i}", "metadata": {}, "source": s.splitlines(True),
          **({} if k == "markdown" else {"execution_count": None, "outputs": []})} for i, (k, s) in enumerate(cells)]
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4" if gpu else "none", "isInternetEnabled": True, "isGpuEnabled": gpu, "language": "python", "sourceType": "notebook"}}
    json.dump({"cells": c, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}, open(f"notebooks/{name}.ipynb", "w"), indent=1, ensure_ascii=False)


SETUP = f"""# get the code; every step stops the notebook if it fails
import glob, json, os, shutil, subprocess
def run(cmd, cwd='{R}'):
    print('$', cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=cwd)
    for line in p.stdout:
        if line.strip() and not any(w in line for w in ('reconstructing', 'downloading', 'HF_TOKEN')):
            print(line, end='', flush=True)
    assert p.wait() == 0, 'step failed'
if not os.path.exists('{R}'):
    run('git clone -q https://github.com/aryankad1an/hinglish-turn {R}', cwd='/')
run('git log -1 --oneline')
run('pip install -q silero-vad onnxruntime onnx')"""


LINK = """# Kaggle inputs are read-only, so link every prepared file into one writable folder
D = '/tmp/D'
for s in ('train', 'test', 'calls', 'calls_all', 'real'):
    os.makedirs(f'{D}/{s}', exist_ok=True)
    for f in glob.glob(f'/kaggle/input/**/{s}/*', recursive=True):
        to = f'{D}/{s}/{os.path.basename(f)}'
        if os.path.basename(f).startswith(('meta_', 'audio_', 'text', 'ctx')) and not os.path.exists(to):
            os.symlink(f, to)
    print(s, len(os.listdir(f'{D}/{s}')), 'files')"""

TOGETHER = f"""X = os.environ.get('EXTRA', '')            # only used for dry runs
import torch
def together(cmds):
    # one training run per GPU at a time
    n = max(1, torch.cuda.device_count())
    for i in range(0, len(cmds), n):
        ps = []
        for g, c in enumerate(cmds[i: i + n]):
            print('$', c, flush=True)
            ps.append(subprocess.Popen('python ' + c, shell=True, cwd='{R}', env={{**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)}}))
        assert [p.wait() for p in ps] == [0] * len(ps), 'step failed'"""


nb("01_prepare_data", [
    ("markdown", "# 1. Prepare data\nCPU only, internet on. **Save Version > Save & Run All**, so the output can feed the later notebooks."),
    ("code", SETUP),
    ("code", f"""caps = '{{"hin": 1000000, "eng": 1000000}}'
run(f"python data/prepare.py --repo pipecat-ai/smart-turn-data-v3.2-test --caps '{{caps}}' --out {W}/test")
run('python data/prepare.py --out {W}/train')"""),
    ("code", f"""import pandas as pd
for s in ('train', 'test'):
    m = pd.concat(map(pd.read_parquet, glob.glob(f'{W}/{{s}}/meta_*.parquet')))
    print(s, len(m), 'no speech found:', round((m.speech_end < 0).mean(), 4))
    print(m.groupby(['language', 'endpoint_bool', 'synthetic'], dropna=False).size())
run('du -sh {W}/train {W}/test')"""),
], False)

nb("02_calls_and_baselines", [
    ("markdown", "# 2. Real Hindi calls, and how published models do on them\nGPU T4 x2, internet on. Needs no other notebook."),
    ("code", SETUP),
    ("code", f"""from huggingface_hub import snapshot_download
calls = snapshot_download('datahiveai/hindi-conversations-sample', repo_type='dataset', allow_patterns='preview/*.mp3')
run(f'python data/cut_calls.py --calls {{calls}}/preview --out {W}/calls --all_out {W}/calls_all')
run('python data/transcribe.py --folders {W}/calls_all')"""),
    ("code", f"""import pandas as pd
m = pd.read_parquet('{W}/calls_all/meta_000.parquet').merge(pd.read_parquet('{W}/calls_all/text.parquet'), on='id')
m[m.in_test][['id', 'text']].to_parquet('{W}/calls/text.parquet')
print('empty transcripts:', round((m.text == '').mean(), 4))
print(m.sample(12, random_state=0)[['endpoint_bool', 'gap_ms', 'text']].to_string())
run('python eval/baselines.py --tests calls={W}/calls --out {W}/runs')
run('python eval/evaluate.py --runs {W}/runs --test calls --folder {W}/calls --latency 20 --focus smart-turn')"""),
    ("code", f"""from IPython.display import Image, Markdown, display
display(Markdown(open('{W}/runs/report_calls_equal/results.md').read()))
display(Image('{W}/runs/report_calls_equal/delay_vs_interruptions.png'))"""),
], True)

nb("03_transcripts", [
    ("markdown", "# 3. Transcripts for the training data\nGPU T4 x2, internet on. Add the output of notebook 1 as input."),
    ("code", SETUP), ("code", LINK),
    ("markdown", "One process per GPU."),
    ("code", f"""import torch
n = max(1, torch.cuda.device_count())
ps = [subprocess.Popen(f'python data/transcribe.py --shard {{i}}/{{n}} --folders {{D}}/test {{D}}/train', shell=True, cwd='{R}') for i in range(n)]
assert [p.wait() for p in ps] == [0] * n, 'transcription failed'"""),
    ("code", f"""import pandas as pd
for s in ('train', 'test'):
    os.makedirs(f'{W}/{{s}}', exist_ok=True)
    for f in glob.glob(f'{{D}}/{{s}}/text*'):
        shutil.copy(f, f'{W}/{{s}}/')
    t = pd.concat(map(pd.read_parquet, glob.glob(f'{W}/{{s}}/text*.parquet')))
    m = pd.concat(map(pd.read_parquet, glob.glob(f'{{D}}/{{s}}/meta_*.parquet'))).merge(t, on='id')
    print(s, len(t), 'empty:', round((t.text == '').mean(), 4))
    print(m.sample(min(8, len(m)), random_state=0)[['language', 'endpoint_bool', 'text']].to_string())"""),
], True)

nb("03b_real_calls", [
    ("markdown", "# 3b. Real conversations to learn from\nGPU T4 x2, internet on. Needs no other notebook.\n\n"
     "Two-channel calls in other languages, recorded the same way as the Hindi test calls and labelled by the same rule. How a voice winds down is partly shared between languages. "
     "Calls from any country that appears in the Hindi test set are left out, so no test speaker is likely to be in here."),
    ("code", SETUP),
    ("code", f"""from huggingface_hub import snapshot_download
SETS = {{'english': 'eng', 'en-us': 'eng', 'russian': 'rus', 'vietnamese': 'vie', 'indonesian': 'ind', 'italian': 'ita', 'arabic': 'ara'}}
ps = []
for k, (name, lang) in enumerate(SETS.items()):
    f = snapshot_download(f'datahiveai/{{name}}-conversations-sample', repo_type='dataset', allow_patterns='preview/*')
    ps.append(subprocess.Popen(f'python data/cut_calls.py --calls {{f}}/preview --out {W}/real --lang {{lang}} --prefix {{name}}_ --part {{k}} --per_speaker 150 --skip IN,PK,SA,ET', shell=True, cwd='{R}'))
assert [p.wait() for p in ps] == [0] * len(ps), 'cutting failed'
run('python data/transcribe.py --folders {W}/real')"""),
    ("code", f"""import pandas as pd
m = pd.concat(map(pd.read_parquet, glob.glob('{W}/real/meta_*.parquet')))
print(m.groupby(['language', 'endpoint_bool']).agg(clips=('id', 'size'), calls=('call', 'nunique'), gap_ms=('gap_ms', 'median')))
assert m.id.is_unique
run('du -sh {W}/real')"""),
], True)

nb("04_train", [
    ("markdown", "# 4. Train\nGPU T4 x2, internet on. Add the outputs of notebooks 1, 2, 3 and 3b as inputs."),
    ("code", SETUP), ("code", LINK.replace("os.symlink(f, to)", "shutil.copy(f, to)").replace("so link every", "and slow to read at random, so copy every")),
    ("code", f"""C = f'--train {{D}}/train --tests std={{D}}/test calls={{D}}/calls --out {W}/runs {{X}}'
REAL = f'--real {{D}}/real'
assert all(glob.glob(f'{{D}}/{{s}}/text*') for s in ('train', 'test', 'calls', 'calls_all', 'real')), 'add the outputs of notebooks 2, 3 and 3b'
""" + TOGETHER),
    ("markdown", "Smoke test: each model must be able to memorise 200 clips."),
    ("code", """if not X:
    run('python tests/test_precision.py')
    together([f'train/train.py --mode {m} --overfit 200 --epochs 30 --lr 1e-4 --train {D}/train --tests std={D}/test --out /tmp/smoke' for m in ('audio', 'text', 'fused')])"""),
    ("markdown", "The `-synth` runs leave the real calls out, to show what they add."),
    ("code", """together([f'train/train.py --mode audio {REAL} {C}', f'train/train.py --mode text {REAL} {C}',
          f'train/train.py --mode audio --tag=-synth {C}', f'train/train.py --mode text --tag=-synth {C}'])"""),
    ("code", f"""I = lambda t: f'--init {W}/runs/audio{{t}}_s0.pt {W}/runs/text{{t}}_s0.pt'
together([f'train/train.py --mode fused --seed {{s}} {{I("")}} {{REAL}} {{C}}' for s in (0, 1, 2)] + [f'train/train.py --mode fused --tag=-synth {{I("-synth")}} {{C}}'])"""),
    ("markdown", "Adapt to real Hindi calls, always testing on calls the model has not heard. Alongside: does a larger audio encoder help?"),
    ("code", f"""together([f"train/adapt.py --ckpt {W}/runs/fused_s0.pt --train {{D}}/train {{REAL}} --calls {{D}}/calls --calls_all {{D}}/calls_all --out {W}/runs {{X.replace('--random_init', '')}}",
          f'train/train.py --mode audio --encoder openai/whisper-base --tag=-base {{REAL}} {{C}}'])"""),
], True)

nb("05_evaluate", [
    ("markdown", "# 5. Export and evaluate\nCPU only, internet on. Add the outputs of notebooks 1 to 4 as inputs.\n\nNo GPU, so it can be repeated freely."),
    ("code", SETUP), ("code", LINK),
    ("code", f"""src = os.path.dirname(glob.glob('/kaggle/input/**/runs/fused_s0.pt', recursive=True)[0])
for d in glob.glob('/kaggle/input/**/runs/scores', recursive=True):       # round one, and round two if it was added
    shutil.copytree(d, '{W}/runs/scores', dirs_exist_ok=True)
run(f'python serve/export.py --ckpt {{src}}/fused_s0.pt --out {W}/model')"""),
    ("markdown", "Score the published models and our INT8 file on the same clips."),
    ("code", f"""B, ri = os.environ.get('BASE', ''), '--random_init' if 'random_init' in os.environ.get('EXTRA', '') else ''
run(f'python eval/baselines.py --tests calls={{D}}/calls std={{D}}/test --out {W}/runs --onnx fused-int8={W}/model/model_int8.onnx {{ri}} {{B}}')"""),
    ("code", f"""from IPython.display import Image, Markdown, display
lat = json.load(open('{W}/model/export_report.json'))['model_int8.onnx']['p50_ms']
from huggingface_hub import snapshot_download
hindi = snapshot_download('datahiveai/hindi-conversations-sample', repo_type='dataset', allow_patterns='preview/*.mp3')
run(f'python data/cut_calls.py --calls {{hindi}}/preview --out /tmp/facts')            # length of each reply, to test stricter labels
for test, folder, view in (('calls', 'calls', 'equal'), ('std', 'test', 'equal'), ('std', 'test', 'raw')):
    run(f'python eval/evaluate.py --runs {W}/runs --test {{test}} --view {{view}} --folder {{D}}/{{folder}} --latency {{lat}} ' + ('--facts /tmp/facts' if test == 'calls' else ''))
    display(Markdown(open(f'{W}/runs/report_{{test}}_{{view}}/results.md').read()))
display(Image('{W}/runs/report_calls_equal/delay_vs_interruptions.png'))"""),
], False)

nb("05b_context", [
    ("markdown", "# 5b. State of the conversation at every pause\nCPU only, internet on. Add the outputs of notebooks 2 and 3b as inputs.\n\n"
     "Timing of both speakers up to the pause: how long this turn has run, how this speaker usually pauses, when the other person last spoke. Nothing from after the pause is used."),
    ("code", SETUP), ("code", LINK),
    ("code", f"""from huggingface_hub import snapshot_download
SETS = {{'english': 'eng', 'en-us': 'eng', 'russian': 'rus', 'vietnamese': 'vie', 'indonesian': 'ind', 'italian': 'ita', 'arabic': 'ara'}}
for s in ('real', 'calls', 'calls_all'):
    os.makedirs(f'{W}/{{s}}', exist_ok=True)
ps = []
for name, lang in SETS.items():
    f = snapshot_download(f'datahiveai/{{name}}-conversations-sample', repo_type='dataset', allow_patterns='preview/*')
    ps.append(subprocess.Popen(f'python data/cut_calls.py --calls {{f}}/preview --lang {{lang}} --prefix {{name}}_ --skip IN,PK,SA,ET --context_only {W}/real/ctx_{{name}}.parquet', shell=True, cwd='{R}'))
f = snapshot_download('datahiveai/hindi-conversations-sample', repo_type='dataset', allow_patterns='preview/*.mp3')
ps.append(subprocess.Popen(f'python data/cut_calls.py --calls {{f}}/preview --context_only {W}/calls/ctx_hindi.parquet', shell=True, cwd='{R}'))
assert [p.wait() for p in ps] == [0] * len(ps), 'cutting failed'
shutil.copy('{W}/calls/ctx_hindi.parquet', '{W}/calls_all/')"""),
    ("markdown", "How far does timing alone go?"),
    ("code", f"""for s in ('real', 'calls'):
    for f in glob.glob(f'{W}/{{s}}/ctx*'):
        shutil.copy(f, f'{{D}}/{{s}}/')
run(f'python eval/context_baseline.py --real {{D}}/real --calls {{D}}/calls --out {W}/runs')"""),
], False)

nb("05c_train_round2", [
    ("markdown", "# 5c. Second round of training\nGPU T4 x2, internet on. Add the outputs of notebooks 1, 2, 3, 3b, 4 and 5b as inputs.\n\n"
     "Larger audio encoder, conversation context, and tuning on Hindi calls together. These choices were made after seeing round-one scores on the Hindi calls; "
     "between round-two models, choose on the validation calls in other languages (the lines starting with ==)."),
    ("code", SETUP), ("code", LINK.replace("os.symlink(f, to)", "shutil.copy(f, to)").replace("so link every", "and slow to read at random, so copy every")),
    ("code", TOGETHER + f"""
C = f'--train {{D}}/train --real {{D}}/real --tests std={{D}}/test calls={{D}}/calls --out {W}/runs {{X}}'
assert all(glob.glob(f'{{D}}/{{s}}/ctx*') for s in ('calls', 'calls_all', 'real')), 'add the output of notebook 5b'
R1 = os.path.dirname(glob.glob('/kaggle/input/**/runs/audio-base_s0.pt', recursive=True)[0])
B = '--encoder openai/whisper-base --checks 3'"""),
    ("code", f"""AU = [f'train/train.py --mode audio --ctx --tag=-base-ctx --seed {{s}} {{B}} {{C}}' for s in (0, 1, 2)]
FU = [f'train/train.py --mode fused --ctx --tag=-base-ctx --seed {{s}} {{B}} --init {W}/runs/audio-base-ctx_s0.pt {{R1}}/text_s0.pt {{C}}' for s in (0, 1, 2)]
together(AU[:2] + [AU[2], FU[0]] + FU[1:])"""),
    ("code", f"""A = f"--train {{D}}/train --real {{D}}/real --calls {{D}}/calls --calls_all {{D}}/calls_all --out {W}/runs {{X.replace('--random_init', '')}}"
together([f'train/adapt.py --ckpt {{c}} {{A}}' for c in (f'{{R1}}/audio-base_s0.pt', '{W}/runs/audio-base-ctx_s0.pt', '{W}/runs/fused-base-ctx_s0.pt')])"""),
], True)

nb("06_final", [
    ("markdown", "# 6. Final comparison\nCPU only, internet on. Add the outputs of notebooks 2, 3b, 4, 5, 5b and 5c as inputs.\n\n"
     "Combines sound with conversation timing, then compares every system on the same Hindi calls. Reuses the scores already computed."),
    ("code", SETUP), ("code", LINK),
    ("code", f"""for d in sorted(glob.glob('/kaggle/input/**/runs/scores', recursive=True)):
    shutil.copytree(d, '{W}/runs/scores', dirs_exist_ok=True)
for f in glob.glob('{W}/runs/scores/*.std.*'):                        # the public test set was reported in notebook 5
    os.remove(f)
ck = glob.glob('/kaggle/input/**/runs/audio-base_s0.pt', recursive=True)[0]
run(f'python eval/combine.py --ckpt {{ck}} --real {{D}}/real --calls {{D}}/calls --runs {W}/runs')"""),
    ("code", f"""from IPython.display import Image, Markdown, display
from huggingface_hub import snapshot_download
hindi = snapshot_download('datahiveai/hindi-conversations-sample', repo_type='dataset', allow_patterns='preview/*.mp3')
run(f'python data/cut_calls.py --calls {{hindi}}/preview --out /tmp/facts')            # length of each reply, to test stricter labels
run(f'python eval/evaluate.py --runs {W}/runs --test calls --folder {{D}}/calls --latency 100 --facts /tmp/facts --focus combined-adapted')
display(Markdown(open('{W}/runs/report_calls_equal/results.md').read()))
display(Image('{W}/runs/report_calls_equal/delay_vs_interruptions.png'))"""),
], False)

nb("07_checks", [
    ("markdown", "# Checks: are the results on calls real, or a mistake of ours?\nGPU T4 x2, internet on. Add the outputs of notebooks 1 and 2 as inputs."),
    ("code", SETUP), ("code", LINK), ("code", "run(f'python eval/diagnose.py --std {D}/test --calls {D}/calls')"),
], True)
