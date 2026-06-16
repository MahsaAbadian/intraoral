# Copy Project Data to a Cluster

This guide shows reliable ways to copy data from this project (`intraoral`) to a remote Linux cluster.

## 1) Prerequisites

- You can SSH into the cluster.
- You know:
  - cluster username (example: `myuser`)
  - cluster host (example: `login.cluster.edu`)
  - destination path (example: `/scratch/myuser/intraoral`)

Optional but recommended: add an SSH config entry in `~/.ssh/config`:

```sshconfig
Host mycluster
  HostName login.cluster.edu
  User myuser
  IdentityFile ~/.ssh/id_ed25519
```

Then you can use `mycluster` instead of `myuser@login.cluster.edu`.

## 2) Preferred method: `rsync` (fast + resumable)

From your local project root (`/Users/mahsaabadian/MachineLearning/intraoral`):

```bash
rsync -avhP \
  --exclude ".git/" \
  --exclude ".venv*/" \
  --exclude "__pycache__/" \
  ./ mycluster:/scratch/myuser/intraoral/
```

Why `rsync`:
- Resumes interrupted transfers
- Copies only changed files on reruns
- Shows progress

## 3) Copy only a specific data folder

Example: copy synthetic outputs only:

```bash
rsync -avhP \
  outputs/synth_smoke/ \
  mycluster:/scratch/myuser/intraoral/outputs/synth_smoke/
```

Example: copy input dataset only:

```bash
rsync -avhP \
  data/teeth3ds/ \
  mycluster:/scratch/myuser/intraoral/data/teeth3ds/
```

## 4) Simpler fallback: `scp`

`scp` works, but is less efficient than `rsync` for large/repeated syncs.

```bash
scp -r ./outputs/synth_smoke mycluster:/scratch/myuser/intraoral/outputs/
```

## 5) Verify files on the cluster

SSH in and check:

```bash
ssh mycluster
cd /scratch/myuser/intraoral
du -sh outputs/synth_smoke
ls outputs/synth_smoke | wc -l
```

For stronger validation, compare checksums for a sample file:

```bash
# local
shasum -a 256 outputs/synth_smoke/O52P1SZT_upper_00_rgb.png

# cluster
ssh mycluster "sha256sum /scratch/myuser/intraoral/outputs/synth_smoke/O52P1SZT_upper_00_rgb.png"
```

## 6) Copy results back from cluster to local

```bash
rsync -avhP \
  mycluster:/scratch/myuser/intraoral/outputs/gsplat_run/ \
  ./outputs/gsplat_run/
```

## 7) Common issues

- Permission denied:
  - Confirm username/SSH key and destination permissions.
- Transfer is slow:
  - Use `rsync` and avoid syncing full project each time.
  - Sync only changed subfolders (`data/`, `outputs/`, etc.).
- Interrupted transfer:
  - Re-run the same `rsync` command; it continues from where it stopped.
