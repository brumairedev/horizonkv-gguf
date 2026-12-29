import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hkv_gguf import (
    L4BlockStore,
    QBoxHybridIndex,
    SlotKVPager,
    TieredContextManager,
    TokenEstimator,
)
from hkv_gguf.qbox_index import embed_text


def test_tokenizer():
    tok = TokenEstimator()
    assert tok.count("") == 0
    assert tok.count("hello") >= 1
    ru_n = tok.count("Привет мир, это тест русского токенизатора для длинного контекста.")
    en_n = tok.count("Hello world, this is a test of the English tokenizer for long context.")
    assert ru_n > 5 and en_n > 5
    big = "\n\n".join([f"Paragraph {i}: " + ("alpha beta gamma delta " * 25) for i in range(20)])
    blocks = tok.split_into_blocks(big, block_tokens=200, overlap_tokens=24)
    assert len(blocks) >= 5, f"expected >=5 blocks, got {len(blocks)}"
    assert all(len(b.strip()) > 0 for b in blocks)
    print(f"[PASS] tokenizer: ru={ru_n}, en={en_n}, blocks={len(blocks)}")


def test_l4_store_and_cold_resume():
    tmp = tempfile.mkdtemp(prefix="hkv_l4_test_")
    try:
        store = L4BlockStore(tmp, dim=128, sbox_size=8)
        rng = np.random.default_rng(42)
        texts = []
        # Include 0x1A byte-safe Cyrillic + code payloads
        for i in range(40):
            txt = f"Block {i} | Секретный код: KEY-{i*137} | data=" + ("x\x1ay" if i == 7 else "abc") * 30
            v = rng.standard_normal(128).astype(np.float32)
            v /= np.linalg.norm(v) + 1e-8
            bid = store.append_block(txt, v, token_count=64, turn_idx=i // 2, role="user" if i % 2 == 0 else "assistant")
            assert bid == i
            texts.append(txt)
        store.flush()
        st = store.stats()
        assert st["block_count"] == 40
        assert st["sbox_count"] == 5
        store.close()

        # Cold resume from disk!
        t0 = time.perf_counter()
        store2 = L4BlockStore(tmp, dim=128, sbox_size=8)
        open_ms = (time.perf_counter() - t0) * 1000
        assert store2.stats()["block_count"] == 40
        for i in [0, 7, 19, 39]:
            got = store2.read_block_text(i)
            assert got == texts[i], f"mismatch on block {i}"
        s_lo, s_hi = store2.load_sbox_envelopes()
        assert s_lo.shape == (5, 128) and s_hi.shape == (5, 128)
        assert np.all(s_lo <= s_hi)
        bids, k_lo, k_hi = store2.load_box_envelopes([0, 2])
        assert len(bids) == 16
        assert np.all(k_lo <= k_hi)
        store2.close()
        print(f"[PASS] l4_store + cold_resume: 40 blocks, 5 sboxes, open={open_ms:.2f}ms, ratio={st['compression_ratio']:.2f}x")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_qbox_needle_recall_500k():
    """Simulate a 500,000-token archive with 5 planted needles across Russian & English & code."""
    tmp = tempfile.mkdtemp(prefix="hkv_500k_test_")
    try:
        store = L4BlockStore(tmp, dim=128, sbox_size=8)
        idx = QBoxHybridIndex(store, dim=128, prune_keep_sboxes=16)
        tok = TokenEstimator()

        needles = [
            (25,  "SECRET_PORT_ALPHA is 49152 and must run on CUDA stream 3."),
            (180, "Секретный пароль базы данных проекта Восток: Vostok-9842-Zebra."),
            (350, "def compute_entropy_bound(kappa: float) -> float: return 0.7134 * kappa ** 2"),
            (520, "Дата релиза патча для ядра HorizonKV-GGUF: 27 декабря 2026 года, билд 4471."),
            (700, "Final budget limit for RTX 3080 Ti VRAM reserve is exactly 768 MiB."),
        ]
        needle_map = dict(needles)
        filler_base = (
            "The system processes background logs, network telemetry, configuration snapshots, "
            "and routine compiler diagnostics across multiple worker threads without unusual errors. "
        )
        # ~750 blocks * ~220 tokens ~ 165k real archived text (tagged with virtual 667 tok to simulate 500k token counts)
        n_blocks = 750
        t0 = time.perf_counter()
        for i in range(n_blocks):
            if i in needle_map:
                txt = filler_base * 2 + " " + needle_map[i] + " " + filler_base
            else:
                txt = f"[log #{i}] " + filler_base * 4
            idx.index_text(txt, token_count=667, turn_idx=i, role="user")
        store.flush()
        ingest_s = time.perf_counter() - t0

        queries = [
            (25,  "Which port is SECRET_PORT_ALPHA configured to use?"),
            (180, "Какой пароль базы данных проекта Восток?"),
            (350, "Show me compute_entropy_bound function definition"),
            (520, "Какая дата релиза и номер билда патча HorizonKV-GGUF?"),
            (700, "What is the VRAM reserve budget for RTX 3080 Ti?"),
        ]
        hits = 0
        prune_ratios = []
        latencies = []
        for expected_bid, q in queries:
            res, tel = idx.search(q, top_k=10, neighbor_radius=0)
            got_ids = [bid for bid, _ in res]
            ok = expected_bid in got_ids
            if ok:
                hits += 1
            prune_ratios.append(tel["sbox_prune_ratio"])
            latencies.append(tel["search_ms"])
            print(
                f"  needle {expected_bid:3d}: {'HIT ' if ok else 'MISS'} | "
                f"rank={got_ids.index(expected_bid)+1 if ok else '-'} | "
                f"prune={tel['sbox_prune_ratio']*100:.1f}% | {tel['search_ms']:.1f}ms"
            )
        store.close()
        assert hits == len(queries), f"needle recall {hits}/{len(queries)}"
        print(
            f"[PASS] qbox_500k_archive: {n_blocks} blocks (~{n_blocks*667:,} virtual tok), "
            f"ingest={ingest_s:.2f}s, recall={hits}/{len(queries)} (100%), "
            f"avg_prune={np.mean(prune_ratios)*100:.1f}%, avg_search={np.mean(latencies):.1f}ms"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_context_manager_over_500k():
    tmp = tempfile.mkdtemp(prefix="hkv_cm_test_")
    try:
        cm = TieredContextManager(
            session_dir=tmp,
            max_ctx_tokens=8192,
            reserve_output_tokens=1024,
            hot_tail_tokens=2048,
            block_tokens=256,
        )
        # Build a giant ~120k-token conversation (15x over the 8k limit!)
        messages = [{"role": "system", "content": "You are a precise coding assistant. Always quote exact codes."}]
        messages.append({
            "role": "user",
            "content": "IMPORTANT DEPLOYMENT FACT: The master activation token is OMEGA-7391-GOLD. " + ("Routine log entry. " * 400),
        })
        messages.append({"role": "assistant", "content": "Understood, I noted the deployment fact."})
        for i in range(60):
            messages.append({
                "role": "user",
                "content": f"Background report #{i}: " + ("Normal server metrics CPU 22% RAM 41% disk ok. " * 120),
            })
            messages.append({"role": "assistant", "content": f"Report #{i} logged."})
        messages.append({"role": "user", "content": "What was the master activation token from our earlier deployment fact?"})

        paged_msgs, tel = cm.prepare_messages(messages)
        assert tel["paged"] is True
        assert tel["final_tokens"] <= tel["budget_tokens"], f"{tel['final_tokens']} > {tel['budget_tokens']}"
        joined = "\n".join(m.get("content", "") for m in paged_msgs)
        assert "OMEGA-7391-GOLD" in joined, "needle missing from paged context!"
        cm.close()
        print(
            f"[PASS] context_manager: orig={tel['orig_tokens']:,} tok -> final={tel['final_tokens']:,} tok "
            f"(budget={tel['budget_tokens']:,}, compression={tel['orig_tokens']/max(1,tel['final_tokens']):.1f}x), "
            f"recalled={tel['recalled_blocks']} blocks, needle=FOUND!"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_proxy_end_to_end():
    """Spin up a tiny mock OpenAI backend and verify proxy handles huge requests + SSE + /hkv/stats."""
    from hkv_gguf.proxy import create_proxy_server

    last_backend_req = {}

    class MockBackend(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path.endswith("/models"):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"object": "list", "data": [{"id": "mock-gguf"}]}).encode())
            elif self.path.endswith("/slots"):
                self.send_response(404)
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            last_backend_req["body"] = body
            txt = "\n".join(m.get("content", "") for m in body["messages"])
            found = "PINEAPPLE-9921" in txt
            reply = f"FOUND={found}"
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunk = {"id": "1", "choices": [{"delta": {"content": reply}, "finish_reason": "stop"}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
                self.wfile.flush()
            else:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                resp = {"id": "1", "choices": [{"message": {"role": "assistant", "content": reply}}], "usage": {"completion_tokens": 3}}
                self.wfile.write(json.dumps(resp).encode())

    b_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockBackend)
    b_port = b_srv.server_address[1]
    threading.Thread(target=b_srv.serve_forever, daemon=True).start()

    tmp = tempfile.mkdtemp(prefix="hkv_proxy_test_")
    try:
        p_srv = create_proxy_server(
            host="127.0.0.1",
            port=0,
            backend_url=f"http://127.0.0.1:{b_port}/v1",
            sessions_root=tmp,
            max_ctx_tokens=4096,
            reserve_output_tokens=512,
            hot_tail_tokens=1024,
        )
        p_port = p_srv.server_address[1]
        threading.Thread(target=p_srv.serve_forever, daemon=True).start()

        msgs = [
            {"role": "system", "content": "Helper."},
            {"role": "user", "content": "Remember codename PINEAPPLE-9921. " + ("padding text " * 200)},
            {"role": "assistant", "content": "Saved."},
        ]
        for i in range(25):
            msgs.append({"role": "user", "content": f"Noise {i}: " + ("server log ok " * 100)})
            msgs.append({"role": "assistant", "content": "Ack."})
        msgs.append({"role": "user", "content": "What was the codename?"})

        # Non-stream test
        req = urllib.request.Request(
            f"http://127.0.0.1:{p_port}/v1/chat/completions",
            data=json.dumps({"model": "mock-gguf", "messages": msgs, "stream": False}).encode(),
            headers={"Content-Type": "application/json", "X-HKV-Session": "test-sess-1"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            paged_hdr = r.headers.get("X-HKV-Paged")
            out = json.loads(r.read().decode())
        assert paged_hdr == "true", f"expected X-HKV-Paged=true, got {paged_hdr}"
        assert out["choices"][0]["message"]["content"] == "FOUND=True"

        # Stream test
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{p_port}/v1/chat/completions",
            data=json.dumps({"model": "mock-gguf", "messages": msgs, "stream": True}).encode(),
            headers={"Content-Type": "application/json", "X-HKV-Session": "test-sess-1"},
        )
        with urllib.request.urlopen(req2, timeout=30) as r:
            sse = r.read().decode()
        assert "FOUND=True" in sse and "[DONE]" in sse

        # Stats endpoint
        st = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{p_port}/hkv/stats", timeout=10).read().decode())
        assert st["global"]["paged_requests"] >= 2
        print(f"[PASS] proxy e2e: non-stream + SSE stream + /hkv/stats OK! paged_reqs={st['global']['paged_requests']}")
        p_srv.shutdown()
    finally:
        b_srv.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_tokenizer()
    test_l4_store_and_cold_resume()
    test_qbox_needle_recall_500k()
    test_context_manager_over_500k()
    test_proxy_end_to_end()
    print("\nALL HORIZONKV-GGUF TESTS PASSED!")
