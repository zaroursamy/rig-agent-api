"""Run after cargo build --release, on an Apple Silicon Mac with the checkpoint."""
import json
import os
import re
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


engine = os.environ.get("INFERENCE_ENGINE", "candle")


def check(turns):
    address = '127.0.0.1:39147'
    base = 'http://' + address
    env = dict(os.environ, INFERENCE_ENGINE=engine, BIND_ADDRESS=address, AGENT_MAX_TURNS=str(turns),
               RUST_LOG='rig_agent_api=debug', QWEN4_CONTEXT_SIZE='1024')
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(['target/release/rig-agent-api'], env=env,
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(180):
                assert proc.poll() is None, 'startup failed'
                try:
                    with urlopen(base + '/health', timeout=2) as res:
                        assert res.read() == b'ok'
                    print('health ok', flush=True)
                    break
                except URLError:
                    time.sleep(1)
            else:
                raise TimeoutError('startup')
            body = json.dumps({'message': "Utilise obligatoirement l’outil add pour calculer 17 + 25, puis donne le résultat."}).encode()
            req = Request(base + '/chat', body, {'Content-Type': 'application/json'})
            try:
                with urlopen(req, timeout=1200) as res:
                    reply = json.load(res)
                print(reply, flush=True)
                assert turns == 2 and '42' in reply['response']
                usage = reply['usage']
                assert usage['input_tokens'] > 0 and usage['output_tokens'] > 0
                assert usage['total_tokens'] == usage['input_tokens'] + usage['output_tokens']
            except HTTPError as e:
                if turns != 1 or e.code != 502:
                    raise
        finally:
            proc.terminate()
            proc.wait(timeout=30)
            log.seek(0)
            trace = re.sub(r'\x1b\[[0-9;]*m', '', log.read().decode())
            print(trace, flush=True)
        assert re.search(r'agent tool invoked.*tool="add".*a=17\.0.*b=25\.0.*result=42\.0', trace)
        if engine == 'candle':
            assert trace.index("system cache ready") < trace.index("listening on")
            cached = re.findall(r'cached_tokens=(\d+)', trace)
            assert len(cached) >= 2 and int(cached[0]) > 0 and cached[0] == cached[1]
        if turns == 1:
            assert 'max turns limit of 1' in trace.lower()
        elif engine == "candle":
            assert re.search(r'agent tool invoked.*?tool result passed to model[^\n]*42', trace, re.S)


check(2)
check(1)
