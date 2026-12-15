"""Local next-token scoring through an offline llama.cpp server.

One server process is started per model from the GGUF weights already installed
by Ollama. Scoring requests ask for the complete pre-sampling next-token
distribution (``n_probs`` = vocabulary size, ``temperature`` = -1), so a
candidate token is never missing from a truncated top-k list.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

SERVER = Path('/Applications/Ollama.app/Contents/Resources/llama-server')
OLLAMA_MODELS = Path(os.path.expanduser('~/.ollama/models'))

# name -> (Ollama library name, tag). Weights are resolved through the manifest.
TOP_FIRST = 256

MODELS = {
    'llama3': ('llama3', 'latest'),
    'qwen2.5': ('qwen2.5', '7b-instruct-q4_K_M'),
    'gemma3': ('gemma3', '12b'),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def weights_path(model: str) -> tuple[Path, str]:
    """Return the GGUF path and its content digest recorded by Ollama."""
    name, tag = MODELS[model]
    manifest = json.loads((OLLAMA_MODELS / 'manifests/registry.ollama.ai/library' / name / tag).read_text())
    layer = next(l for l in manifest['layers'] if l['mediaType'].endswith('image.model'))
    digest = layer['digest'].split(':', 1)[1]
    return OLLAMA_MODELS / 'blobs' / f'sha256-{digest}', digest


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class Scorer:
    """Context manager around one llama-server process for one model."""

    def __init__(self, model: str, gpu_layers: int = 0, context: int = 2048, log_path: Path | None = None):
        self.model = model
        self.gpu_layers = gpu_layers
        self.context = context
        self.log_path = log_path
        self.path, self.weights_digest = weights_path(model)
        self.calls = 0

    def __enter__(self) -> 'Scorer':
        self.port = _free_port()
        # Force the native arm64 slice: a server started from an x86_64 Python
        # would otherwise run under Rosetta, without the GPU.
        command = ['/usr/bin/arch', '-arm64', str(SERVER), '--offline', '--host', '127.0.0.1', '--port', str(self.port),
                   '-m', str(self.path), '-c', str(self.context), '-ngl', str(self.gpu_layers),
                   '--parallel', '1']
        self._log = open(self.log_path, 'wb') if self.log_path else subprocess.DEVNULL
        self.process = subprocess.Popen(command, stdout=self._log, stderr=self._log)
        deadline = time.monotonic() + 300
        while True:
            if self.process.poll() is not None:
                raise RuntimeError(f'llama-server exited with code {self.process.returncode}')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{self.port}/health', timeout=2) as reply:
                    if json.loads(reply.read()).get('status') == 'ok':
                        break
            except OSError:
                pass
            if time.monotonic() > deadline:
                self.process.kill()
                raise RuntimeError('llama-server did not become healthy')
            time.sleep(0.5)
        self.build = self._get('/props').get('build_info', '')
        self.vocab_size = len(self._distribution([self.tokenize('a')[-1]], 10 ** 7))
        return self

    def __exit__(self, *exc) -> None:
        self.process.terminate()
        try:
            self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        if self.log_path:
            self._log.close()

    # -- transport ---------------------------------------------------------
    def _get(self, endpoint: str) -> dict:
        with urllib.request.urlopen(f'http://127.0.0.1:{self.port}{endpoint}', timeout=60) as reply:
            return json.loads(reply.read())

    def _post(self, endpoint: str, payload: dict) -> dict:
        request = urllib.request.Request(
            f'http://127.0.0.1:{self.port}{endpoint}', data=json.dumps(payload).encode(),
            headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=600) as reply:
            return json.loads(reply.read())

    def _distribution(self, tokens: list[int], n_probs: int) -> list[dict]:
        """Top ``n_probs`` entries of the pre-sampling distribution after ``tokens``."""
        reply = self._post('/completion', {
            'prompt': tokens, 'n_predict': 1, 'n_probs': n_probs, 'temperature': -1,
            'top_k': 0, 'top_p': 1, 'min_p': 0, 'cache_prompt': True, 'stream': False, 'seed': 0})
        self.calls += 1
        if reply.get('tokens_evaluated') not in (None, len(tokens)):
            raise RuntimeError(f"evaluated {reply.get('tokens_evaluated')} tokens, expected {len(tokens)}")
        return reply['completion_probabilities'][0]['top_logprobs']

    # -- scoring -----------------------------------------------------------
    def tokenize(self, text: str, chat: bool = False) -> list[int]:
        """Token ids of raw text, or of an already rendered chat template."""
        # The leading special token is added in both formats (rendered templates
        # omit it); template markers are parsed as special tokens only for chat.
        return self._post('/tokenize', {'content': text, 'add_special': True,
                                        'parse_special': chat})['tokens']

    def render_chat(self, user: str) -> str:
        """Render one user turn plus the assistant header with the model's own template."""
        return self._post('/apply-template', {'messages': [{'role': 'user', 'content': user}]})['prompt']

    def token_logprob(self, tokens: list[int], token_id: int, cache: dict) -> dict:
        """Log-probability of ``token_id`` after ``tokens``.

        The 256 most probable tokens are requested first; the complete
        vocabulary is requested only when the wanted token is not among them.
        Both requests return probabilities normalized over the full vocabulary.
        """
        key = tuple(tokens)
        for size in (TOP_FIRST, self.vocab_size):
            if key not in cache or (token_id not in cache[key]['logprob'] and not cache[key]['complete']):
                entries = self._distribution(tokens, size)
                cache[key] = {'logprob': {e['id']: e['logprob'] for e in entries},
                              'complete': len(entries) == self.vocab_size,
                              'top': [{'id': e['id'], 'token': e['token'], 'logprob': e['logprob']}
                                      for e in entries[:5]]}
            if token_id in cache[key]['logprob']:
                return {'token_id': token_id, 'logprob': cache[key]['logprob'][token_id],
                        'top': cache[key]['top']}
        raise RuntimeError(f'token {token_id} missing from the complete distribution')

    def score(self, prefix: str, continuations: dict[str, str], chat: bool = False) -> dict:
        """Log-probability of each continuation string after ``prefix``.

        Each continuation is scored as a chain of next-token probabilities.
        Tokenization is taken from the complete string and must extend the
        tokenization of the prefix unchanged.
        """
        prefix_tokens = self.tokenize(prefix, chat)
        cache: dict = {}
        result = {}
        for label, text in continuations.items():
            full = self.tokenize(prefix + text, chat)
            if full[:len(prefix_tokens)] != prefix_tokens or len(full) <= len(prefix_tokens):
                raise RuntimeError(f'continuation {label!r} changes the prefix tokenization')
            steps = [self.token_logprob(full[:position], full[position], cache)
                     for position in range(len(prefix_tokens), len(full))]
            result[label] = {'logprob': math.fsum(step['logprob'] for step in steps), 'steps': steps}
        return {'prefix_tokens': len(prefix_tokens), 'continuations': result}
