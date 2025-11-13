import subprocess
import time
import requests
import json
import sys

IMAGE = "hkang342/spark-jetlm-fixed:latest"
CONTAINER = "spark-jetlm"
PORT = 30000


def run(cmd):
    """Run a shell command and capture output."""
    return subprocess.run(cmd, shell=True, text=True, capture_output=True)


def ensure_docker():
    print("🔍 Checking Docker availability...")
    p = run("docker ps")
    if p.returncode != 0:
        print("❌ Docker is not running or not installed.")
        print(p.stderr)
        sys.exit(1)


def docker_pull():
    print(f"📥 Pulling image: {IMAGE}")
    p = run(f"docker pull {IMAGE}")
    print(p.stdout)
    if p.returncode != 0:
        print("❌ Failed to pull image.")
        sys.exit(1)


def container_exists():
    """Return True/False if container exists."""
    p = run(f"docker ps -a --filter 'name={CONTAINER}' --format '{{{{.Names}}}}'")
    return CONTAINER in p.stdout.strip().split("\n")


def container_running():
    """Return True/False if container is running."""
    p = run(f"docker ps --filter 'name={CONTAINER}' --format '{{{{.Names}}}}'")
    return CONTAINER in p.stdout.strip().split("\n")


def start_existing_container():
    print(f"▶ Starting existing container: {CONTAINER}")
    p = run(f"docker start {CONTAINER}")
    if p.returncode != 0:
        print("❌ Failed to start existing container.")
        print(p.stderr)
        sys.exit(1)


def run_new_container():
    print(f"🐳 Creating and starting new container: {CONTAINER}")
    cmd = (
        f"docker run -d --gpus all "
        f"-p {PORT}:{PORT} "
        f"--name {CONTAINER} "
        f"{IMAGE} "
        f"python3 -m sglang.launch_server "
        f"--model jet-ai/Jet-Nemotron-2B "
        f"--trust-remote-code "
        f"--host 0.0.0.0 "
        f"--port {PORT}"
    )
    p = run(cmd)
    if p.returncode != 0:
        print("❌ Failed to create container.")
        print(p.stderr)
        sys.exit(1)
    print(f"➡ New container started: {p.stdout.strip()}")


def ensure_container():
    """Main logic for container lifecycle management."""

    if container_exists():
        print("📦 Container already exists.")

        if container_running():
            print("✅ Container is already running. Using it directly.")
            return

        # Exists but not running → start it
        start_existing_container()
        return

    # Container does not exist → create a new one
    run_new_container()


def wait_for_server(timeout_sec=600):
    print("⏳ Waiting for SGLang server to initialize...")
    url = f"http://localhost:{PORT}/get_model_info"

    start = time.time()
    while time.time() - start < timeout_sec:
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                print("🔥 SGLang server is READY!")
                return
        except Exception:
            pass

        print(".", end="", flush=True)
        time.sleep(2)

    print("\n❌ Timeout: SGLang server did not start in time.")

    logs = run(f"docker logs {CONTAINER}")
    print("===== Docker Logs =====")
    print(logs.stdout)
    sys.exit(1)


def stream_chat(prompt: str):
    """Send a streaming chat request."""
    url = f"http://localhost:{PORT}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    payload = {
        "model": "jet-ai/Jet-Nemotron-2B",
        "stream": True,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
    }

    try:
        resp = requests.post(url, headers=headers, json=payload, stream=True, timeout=600)
    except Exception as e:
        print(f"❌ Request error: {e}")
        return

    if resp.status_code != 200:
        print(f"❌ HTTP {resp.status_code}: {resp.text}")
        return

    print("Model: ", end="", flush=True)

    for line in resp.iter_lines():
        if not line:
            continue
        if not line.startswith(b"data: "):
            continue

        data = line[6:].decode()
        if data == "[DONE]":
            break

        try:
            obj = json.loads(data)
            delta = obj["choices"][0]["delta"].get("content", "")
            if delta:
                print(delta, end="", flush=True)
        except Exception:
            pass

    print()


def main():
    ensure_docker()
    docker_pull()
    ensure_container()
    wait_for_server()

    print("\n💬 JetLM Chat CLI (type 'exit' to quit)")
    print("--------------------------------------")

    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if prompt.lower() in ("exit", "quit"):
            break

        if not prompt:
            continue

        stream_chat(prompt)


if __name__ == "__main__":
    main()
