"""Copy the car code and a policy to the Pi, and make that policy the one the start-up service drives with (T23).
Runs on the PC.

    python pi/push_to_pi.py policies/<name>.onnx     # code + this policy (with its .json), set as current, restart
    python pi/push_to_pi.py                           # code only; keeps the current policy
    python pi/push_to_pi.py --install                 # first time: also install and enable the start-up service
    python pi/push_to_pi.py --stop | --start | --status   # the service (stop it to run car_loop.py by hand)
    python pi/push_to_pi.py --get-maps [N]            # copy the N newest drive maps (default 3) to maps/ here
    ... --no-restart                                  # copy only; a drive in progress goes on (new code from the one after)
    ... --host <address>                              # the Pi's address, if it is not found by itself

The service (pi/legocar.service -> pi/autodrive.sh) starts at boot, connects to the hub when it is on and waits:
nothing moves until the hub button is pressed; pressing it again stops the car. Logs in with Pi_USER /
Pi_Password from the repo's .env (git-ignored, never printed); host: --host, else Pi_HOST from .env, else <Pi_USER>.local,
else the Pi's own hotspot 10.42.0.1. Needs paramiko.
"""
import argparse
import re
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def env_file() -> Path:
    """The repo's .env; from a git worktree, the main checkout's."""
    if (ROOT / ".env").exists():
        return ROOT / ".env"
    import subprocess
    common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    return Path(common).parent / ".env"


def read_env():
    env = {}
    for line in env_file().read_text().splitlines():
        m = re.match(r"\s*([A-Za-z_]+)\s*=\s*(.*?)\s*$", line)
        if m and not line.lstrip().startswith("#"):
            env[m.group(1).lower()] = m.group(2).strip('"').strip("'")
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", nargs="?", help="policies/<name>.onnx to drive with")
    ap.add_argument("--install", action="store_true")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--stop", action="store_true")
    g.add_argument("--start", action="store_true")
    g.add_argument("--status", action="store_true")
    g.add_argument("--get-maps", type=int, nargs="?", const=3, default=None, metavar="N",
                   help="copy the N newest maps (logs/*_map.png, default 3) from the Pi to maps/")
    ap.add_argument("--no-restart", action="store_true",
                    help="copy only, a drive in progress goes on; car_loop.py loads the code when it starts, so the "
                         "drive after the one waiting or running now uses it")
    ap.add_argument("--host", help="the Pi's address (else Pi_HOST from .env, <Pi_USER>.local, 10.42.0.1)")
    a = ap.parse_args()

    import paramiko
    env = read_env()
    user, pw = env["pi_user"], env["pi_password"]
    hosts = [h for h in (a.host, env.get("pi_host"), f"{user}.local", "10.42.0.1") if h]
    host = None
    for h in hosts:
        try:
            socket.create_connection((h, 22), timeout=3).close()
            host = h
            break
        except OSError:
            pass
    if host is None:
        sys.exit(f"Pi not reachable (tried {len(hosts)} addresses: --host, Pi_HOST from .env, <user>.local, 10.42.0.1)")
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(host, username=user, password=pw, timeout=10, allow_agent=False, look_for_keys=False)
    home = f"/home/{user}"
    base = f"{home}/legocar_rl"

    def run(cmd, sudo=False, timeout=60):
        _, so, se = c.exec_command(("sudo -S -p '' " if sudo else "") + cmd, timeout=timeout)
        if sudo:
            so.channel.sendall((pw + "\n").encode())
        out = (so.read() + se.read()).decode(errors="replace").replace(pw, "***")
        return so.channel.recv_exit_status(), out.strip()

    def service(action):
        code, out = run(f"systemctl {action} legocar", sudo=True)
        print(f"service {action}: {'ok' if code == 0 else out}")

    if a.stop or a.start:
        service("stop" if a.stop else "start")
    if a.status:
        print(run("systemctl is-active legocar; systemctl is-enabled legocar; cat ~/legocar_rl/policies/current.txt; "
                  "tail -5 $(ls -t ~/legocar_rl/logs/autodrive_*.log 2>/dev/null | head -1) 2>/dev/null")[1])
    if a.get_maps:
        code, out = run(f"ls -t {base}/logs/*_map.png 2>/dev/null | head -{int(a.get_maps)}")
        names = [ln.strip() for ln in out.splitlines() if ln.strip().endswith(".png")]
        dest = ROOT / "maps"
        dest.mkdir(exist_ok=True)
        sftp = c.open_sftp()
        for f in names:
            local = dest / Path(f).name
            sftp.get(f, str(local))
            print("map:", local)
        sftp.close()
        if not names:
            print("no maps on the Pi yet (drives since the --map change make them)")
        c.close()
        return
    if a.stop or a.start or a.status:
        c.close()
        return

    sftp = c.open_sftp()
    n = 0
    for sub, pats in (("legocar", ("*.py",)), ("pi", ("*.py", "*.sh", "*.service"))):
        run(f"mkdir -p {base}/{sub} {base}/policies {base}/logs")
        for pat in pats:
            for f in sorted((ROOT / sub).glob(pat)):
                # Unix line endings: a Windows checkout may have CRLF, which bash on the Pi refuses
                with sftp.open(f"{base}/{sub}/{f.name}", "wb") as fh:
                    fh.write(f.read_bytes().replace(b"\r\n", b"\n"))
                n += 1
    print(f"{host}: copied {n} code files to {base}")
    if a.policy:
        pol = Path(a.policy)
        for f in (pol, pol.with_suffix(".json")):
            if not f.exists():
                sys.exit(f"{f} not found (a policy needs its .onnx and .json)")
            sftp.put(str(f), f"{base}/policies/{f.name}")
        with sftp.open(f"{base}/policies/current.txt", "w") as fh:
            fh.write(pol.name + "\n")
        print(f"policy {pol.name} copied and set as current")
    if a.install:
        unit = (ROOT / "pi" / "legocar.service").read_text().replace("\r\n", "\n").replace("PI_USER", user)
        with sftp.open(f"{base}/legocar.service.tmp", "w") as fh:
            fh.write(unit)
        code, out = run(f"cp {base}/legocar.service.tmp /etc/systemd/system/legocar.service", sudo=True)
        run(f"rm -f {base}/legocar.service.tmp")
        if code:
            sys.exit("install failed: " + out)
        run("systemctl daemon-reload", sudo=True)
        service("enable")
    sftp.close()
    code, _ = run("systemctl is-enabled legocar")
    if code == 0 and a.no_restart:
        print("not restarted: the drive after the one waiting or running now uses the new code "
              "(restart for the next press; autodrive.sh or service changes need a restart)")
    elif code == 0:
        service("restart")      # picks up the new code and policy (a drive in progress stops cleanly)
    else:
        print("start-up service not installed (run once with --install)")
    c.close()


if __name__ == "__main__":
    main()
