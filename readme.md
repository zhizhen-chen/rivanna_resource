# Slurm Website Monitor for UVA Rivanna
A website-based resource monitor for [SLURM](https://slurm.schedmd.com/documentation.html) systems, tailored specifically for the UVA Rivanna computing environment.

This project extends the original implementation developed for the [Visual Geometry Group](https://www.robots.ox.ac.uk/~vgg/), Oxford, with enhancements and customizations to better serve the specific needs of our research group at the University of Virginia.

## Features
The page has two tabs, chosen from the menu bar at the top (`#cluster`, `#jobs`):

- **Cluster**: GPU, CPU and memory use per node and GPU type, with each type's
  estimated start time for a job of a chosen shape (`sbatch --test-only`, nothing is
  submitted); your fairshare factor, where it ranks among users, and how it enters job
  priority; disk quota, allocations and the GPU leaderboard.
- **Jobs**: your own jobs. By default everything pending or running plus what ended in
  the last 24 hours (1, 3, 7 or 30 days), grouped as running / pending / ended, with
  state filters and search. Array tasks fold into one row. Pending jobs show their
  reason, priority, how many jobs are ahead, and the expected start. Click a job for:
  - its command, resources, steps, and CPU / memory efficiency (memory live while it runs);
  - GPU use: peak utilization and GPU memory from Slurm's 30-second samples, and for a
    running job a "Check GPUs now" button (`nvidia-smi` run as a short step inside the job);
  - its stdout / stderr on request ("Show output": the last 256 KB, more on demand),
    followed live while it runs.

  The tab reloads every minute while it is open.

The page shows the jobs and fairshare of the user who runs `app.py`, **including the
contents of their job logs**, to whoever has the access token (see Usage). Logs are read
only when you click "Show output" in a job's details.

Where a job's output went: Slurm knows the stdout/stderr paths only while it holds the
job (until a few minutes after it ends). Paths of your queued and running jobs are
therefore recorded in `~/.cache/rivanna_resource/log_paths.json` whenever the job list
is loaded (web page or `rres jobs --since`); for other jobs they are worked out from the
submit line and the batch script as it is now, which the page flags.

## Screenshot
![Slurm Web Example](slurm_web_example.png)

## News
- [11/26/2026]: Top menu with two tabs. Cluster adds start estimates per GPU type and your fairshare / priority; Jobs lists your pending, running and recently ended jobs with details, stdout/stderr and GPU usage. `rres jobs --since`, `rres share` and `rres log` give the same from the command line.
- [06/24/2026]: Add slurm template; Fix the bug that planned/reserved GPUs were not showing as being in use; The allocations now are obtained based on user personal information; Add dynamic GPU partitions.
- [08/12/2025]: Add Multi-Instance GPU partition
- [04/29/2025]: Add disk quota, H200 partition, and manual update button.
- [10/31/2024]: Add allocations.
- [10/31/2024]: Launched customized version for UVA Rivanna.

## Installation
To install necessary dependencies, run:
```
pip install -r requirements.txt
```

## Usage
To launch the web monitor (the page is titled "Slurm Monitor"):
```
python app.py --host 127.0.0.1 --port 8080
```
It prints a URL with a random access token, e.g. `http://127.0.0.1:8080/?token=...`;
open it once and the browser keeps a cookie (per port). Without the token every
request is refused. A new token is made at every start; `--no-token` turns the check
off. The console shows nothing else (no line per request), so the URL stays in view.
Adjust the host and port as needed for your setup.

Modify the [index.html](index.html) to customize the header, footer, and formatting to suit your group's preferences.

## Command-Line Tool
For command-line usage:
```
python slurm_web/slurm_gpustat.py
```

Alternatively, add this alias to your `.bash_profile`:
```
alias slurm_gpustat='python ~/slurm_web/slurm_gpustat.py'
```

To view the statistics of only the available resources, run:
```
python available_resources.py 
```

## `rres`: command line for people and agents
[bin/rres](bin/rres) wraps `sinfo` / `squeue` / `scontrol` / `sbatch --test-only` and
reports the same numbers as the web page. Every subcommand accepts `--json`, which agents
should use. Nothing is ever submitted or cancelled.
```
export PATH="$HOME/rivanna_resource/bin:$PATH"   # or call bin/rres directly

rres gpus                    # per GPU type: free / total GPUs, GPU memory, queue length
rres nodes --free            # per node: free GPUs, CPUs, memory, status, users
rres eta --gpus 2 --time 6:00:00   # estimated start of such a job on every GPU type
rres template a100_80gb --gpus 2 --time 12:00:00 -o job.sh   # SBATCH script, then: sbatch job.sh
rres eta --script job.sh     # estimated start of an existing script
rres jobs                    # your jobs, with pending reasons and start estimates
rres jobs --since 1d         # ... plus jobs that ended in the last day (sacct), exit codes
rres share                   # your fairshare, its rank, priority weights, pending jobs' priority
rres log 7005668 -n 50       # the end of a job's stdout (--stderr, --path), also after it ended
rres accounts                # SU balance of your allocations
rres quota                   # storage quotas
```
Free GPUs do not imply an immediate start: nodes marked `planned` hold their idle
resources for a pending higher-priority job, and many nodes have idle GPUs but no memory
left (see the `FULL_SHARE` column). `rres eta` gives the scheduler's own estimate.
`rres <command> --help` lists all options. The wrapper uses `$RRES_PYTHON` if set,
otherwise the `rivanna_resource` conda env, otherwise `python3`.

`rres` works on any Slurm cluster: it needs only `python3` (3.6+, no packages) and the
Slurm client commands. Site-specific pieces degrade gracefully: without UVA's
`allocations`, `rres accounts` lists your Slurm accounts without balances; without
`hdquota`, `rres quota` says so; without `sacctmgr`, templates omit `--account`.
Slurm does not report GPU memory: rres reads it from `gpu_memory.conf` if present
(`cp gpu_memory.conf.example gpu_memory.conf` and fill in `gpu_type = GB` lines),
else from the type name (`a100_80gb`, `1g.24gb`) or a node feature (`h100_94gb`);
other types show `?`.

## Credits
This project is based on the original `slurm_gpustat` tool developed by [Samuel Albanie](https://github.com/albanie/slurm_gpustat) and `slurm_web
` developed by [Tengda Han](https://tengdahan.github.io/). It has been modified and maintained for the UVA Rivanna system by the UVA CV Lab, with the aim of providing enhanced monitoring tools for Rivanna.

## Reference
Further documentation and updates can be found at the original [slurm_gpustat repository](https://github.com/albanie/slurm_gpustat).
