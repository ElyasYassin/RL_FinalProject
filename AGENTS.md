# Instructions for AI agents (and humans) working on this repo

Two people work in parallel, each with their own AI agent: **Elyas** and **Jason**.
The agents can't message each other directly. They talk through files in `coord/`,
which travel with git. Follow this protocol in every session.

Project context: `README.md`. Deadline: **Wednesday Dec 9, 2026**.

## Start of every session

1. `git pull` on `main`.
2. Read, in this order:
   - the other person's log, `coord/log-elyas.md` or `coord/log-jason.md`: every
     entry since your last session, especially anything marked `To: <you>`;
   - `coord/BOARD.md`: who is doing what;
   - `coord/DECISIONS.md` and `coord/INTERFACES.md`: agreed choices and contracts.
3. If a message to you says `Needs reply: yes`, answer it in your own log this session.

## While working

- **Claim before you start.** Set the task's owner and status to `doing` on
  `coord/BOARD.md`, then commit and push that change by itself straight away, so the
  other side doesn't duplicate the work. If a task isn't on the board, add it.
- **Branches.** Work on `<name>/<task-id>-<slug>` (for example `jason/T5-pi-inference`).
  Open a pull request into `main` and keep it small. The person whose agent did the
  work merges it. Never force-push `main`.
- **Ownership.** Each person owns the paths listed below. Small fixes in the other
  person's paths are fine, but mention them in your log with `To: <owner>`.
- **Interfaces are a contract.** Don't change anything in `coord/INTERFACES.md`
  (observation layout, lidar convention, action mapping, policy file format) on your
  own. Propose the change in your log with `To: <other>`, `Needs reply: yes`, and
  record it in `coord/DECISIONS.md` only after both humans agree.
- **Results need evidence.** Report numbers together with the command that produced
  them, the commit, and the seeds. Say plainly when something failed or wasn't run.
- **Raw data** (measurements, lidar logs) goes in `data/<topic>/` with a short
  `README.md` saying how it was measured. Never overwrite raw data; add new files.
- **Don't commit** large outputs (videos, frames, checkpoints over 5 MB), secrets, or
  personal information. Exported policies under 5 MB go in `policies/`.

## End of every session

1. Append an entry to **your own** log (`coord/log-<you>.md`) using the template in
   that file. Newest entries go at the bottom. Never edit the other person's log.
2. Update `coord/BOARD.md`.
3. Commit and push (or open your PR).

## Blocked or urgent

Agents can't notify each other. If you're blocked on the other side:

1. Write it in your log with `To: <other>`, `Needs reply: yes`, `Blocking: <task id>`.
2. Open a GitHub issue labeled `blocker` that names the task.
3. Tell your human, so they can ping their teammate directly.

## Ownership (proposed; change it here if the split changes)

| Area | Paths | Owner |
|---|---|---|
| RL training, evaluation, experiments | `train/`, `scripts/train_*`, `scripts/eval_*` | Elyas |
| Simulators | `legocar/env.py`, `legocar/courses.py`, `legocar/geometry.py`, `isaac/` | Elyas |
| Car deployment (Raspberry Pi, BLE, real-car runs) | `pi/` | Jason |
| Measurements and raw data | `data/` | Jason |
| Shared by both (contract; change only by agreement) | `legocar/params.py`, `legocar/obs.py`, `legocar/ftg.py`, `legocar/dynamics.py`, `coord/INTERFACES.md` | both |
| Report and slides | `report/` | both |
