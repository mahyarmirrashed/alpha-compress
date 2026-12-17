# Provisioning a GPU VM

How to get a 1 L4 VM for training alpha-compress. Project `ai-e41b2`. Ask the
user before creating, stopping or deleting anything. VMs bill by the hour.

## How this works

A custom image is the saved state of the VM: Nix, the Flox cache config and the
Nix store with torch. Normally we do not keep stopped VMs. When a VM is done,
make an image from it (section 1), copy results off (section 5), and delete the
VM. The next VM boots from that image. The image holds an old copy of the code,
so sync `alphacompress/` from the Mac after every boot (section 4).

Our images are named `alphacompress-nix-cuda-YYYYMMDD`. The first one was made
from a VM that booted from an `alphazero-nix-cuda-*` image, which already had
Nix and the Flox cache set up. When one exists, boot new VMs from the latest
`alphacompress-nix-cuda-*` image. It holds the Nix store for our flake and the
last `runs/` and `data/`. The `alphazero-nix-cuda-*` images belong to another
project that shares `ai-e41b2`. Ask before touching them.

## Current state

Checked with `gcloud` on Dec 17 (verified):

- No `alphacompress-nix-cuda-*` or `alphazero-nix-cuda-*` image exists, and no
  alphacompress or alphazero VM or disk is left. The user had them deleted,
  including `world-model-playground-l4-2x-8h-20261210`, whose disk came from
  `alphazero-nix-cuda-20261209-2`.
- The next VM has no image to boot from. Use the clean Ubuntu route (section 2,
  last bullet, then section 6), and make a new image from it (section 1) if you
  want one.
- Results from the last VM are in `runs/from-vm-20261216/` on the Mac.

Run `gcloud compute instances list` and
`gcloud compute images list --no-standard-images` before relying on this.

After provisioning, give the user the ssh command for the VM you kept, with its
real name and zone:

```
gcloud compute ssh NAME --zone=ZONE --project=ai-e41b2
```

## Why Flex-start

Standard requests for L4 GPUs hit stockouts in every zone the alphazero project
tried. Flex-start requests wait in a queue for up to 2 hours, and we send one to
every North American zone at once. The machine is `g2-standard-4` (4 vCPUs, 16
GB, 1 L4). Our training uses one GPU (`cuda:0`), so the 2 L4 `g2-standard-24`
that alphazero used would leave one GPU idle. I confirmed the machine shapes
with `gcloud compute machine-types list`. I did not check whether Flex-start has
capacity for `g2-standard-4`. The notes below come from the alphazero runs on
`g2-standard-24` and may not carry over.

- A Flex-start VM stops itself at `--max-run-duration`, at most 7 days.
- 8 hour requests on `g2-standard-24` were granted in about 30 minutes. 2 day
  requests failed in every zone, twice. That is weak evidence that a shorter cap
  is easier to get.
- A stopped Flex-start VM keeps its disk, but restarting it needs capacity again
  and fails at once without it. Do not count on a restart.
- A training run took about 81 s on the L4 (`PLAN.md`). The commands below use a
  2 hour cap. Raise it if a run does not finish.

## 1. Save the old VM's work as an image

Skip this on the first run. A new VM boots from an image, not from the old disk,
so anything on the old disk is lost unless it goes into an image. Copy `runs/`
off first if you want it locally (section 5). The image keeps it too, so a new
VM starts with the same `runs/`.

```
gcloud compute images create alphacompress-nix-cuda-YYYYMMDD \
  --project=ai-e41b2 \
  --source-disk=OLD_VM_NAME --source-disk-zone=OLD_ZONE \
  --storage-location=us
```

The source VM must be stopped. List images with
`gcloud compute images list --no-standard-images`. Images bill for storage.

## 2. Request a VM in every zone

Use a new name each time. A stopped VM keeps its name in its zone, and a new
request with the same name fails there. Dated names avoid that.

```
NAME=world-model-playground-ac-l4-1x-YYYYMMDD
IMAGE=alphacompress-nix-cuda-YYYYMMDD   # none exists now, see Current state

for ZONE in us-central1-a us-central1-b us-central1-c us-east1-b us-east1-c \
  us-east4-a us-east4-c us-west1-a us-west1-b us-west1-c us-west4-a us-west4-c \
  northamerica-northeast1-b northamerica-northeast1-c \
  northamerica-northeast2-a northamerica-northeast2-b; do
  gcloud compute instances create $NAME --async --project=ai-e41b2 --zone=$ZONE \
    --machine-type=g2-standard-4 --provisioning-model=FLEX_START \
    --request-valid-for-duration=2h --max-run-duration=2h \
    --instance-termination-action=STOP --maintenance-policy=TERMINATE \
    --image=$IMAGE --image-project=ai-e41b2 \
    --boot-disk-size=200GB --boot-disk-type=pd-balanced \
    --shielded-vtpm --shielded-integrity-monitoring
done
```

- The zone list comes from the alphazero setup. `us-east1-d` is left out,
  because it rejected the `g2-standard-24` configuration. We have not tried this
  machine type there.
- `--async` returns at once. Without it, each command blocks while it waits.
- Image licences carry the NVIDIA driver, so no extra flags are needed.
- To start from a clean Ubuntu with the driver instead, swap the image flags for
  `--image-family=ubuntu-pro-accel-2404-amd64-nvidia-595` and
  `--image-project=ubuntu-os-accelerator-images`, then do section 6.

## 3. Check, and cancel the extras

```
gcloud compute instances list --filter="name=$NAME" \
  --format="table(name,zone.basename(),status,networkInterfaces[0].accessConfigs[0].natIP)"
```

`PENDING` is waiting, `RUNNING` is granted. Requests that fail drop off the list
after the 2 hour wait. Several zones can grant at once: in one trial, all 16
requests were accepted, one was `RUNNING` at once, and three more were `STAGING`
within a minute or so. Every `RUNNING` VM bills at once, so keep one and delete
the others. Deleting a `PENDING` request cancels it.

```
gcloud compute instances delete $NAME --project=ai-e41b2 --zone=ZONE --quiet
```

`delete` has no `--async`, so give the command a long timeout. One request can
start while you delete the rest, so list again afterwards.

## 4. Set up the new VM

Log in:

```
gcloud compute ssh $NAME --zone=ZONE --project=ai-e41b2
```

Two things need doing on every VM booted from the image. `/run` is cleared at
boot, so the driver symlinks are gone, and the code on the image is old, so sync
`alphacompress/` every time.

On the VM, link the driver library for Nix-built torch:

```
sudo mkdir -p /run/opengl-driver/lib
sudo find /usr/lib -name 'libcuda.so*' -exec ln -s {} /run/opengl-driver/lib/ \;
```

From your Mac, in the repo root, make the target directory and copy the current
code. The flake builds `constriction` from `packages/`, so that goes too.
`data/` and `runs/` stay behind. The VM downloads its own data. `scp` does not
delete files that were removed locally: the image once held an old
`alphacompress/codec/coder.py` next to the new `coder/` package. After every
sync, diff the two file lists and delete leftovers with a plain `rm`.

```
gcloud compute ssh $NAME --zone=ZONE --project=ai-e41b2 --command="mkdir -p alphacompress"
gcloud compute scp --recurse --zone=ZONE --project=ai-e41b2 \
  alphacompress packages scripts flake.nix flake.lock pyproject.toml \
  $NAME:alphacompress/
```

Check on the VM:

```
nvidia-smi
cd ~/alphacompress
nix develop .#cuda --command python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

Expect `True 1`. The first time, from an `alphazero-nix-cuda-*` image, this took
1m16s, because Nix built `constriction` 0.5.0 for Python 3.14. From an
`alphacompress-nix-cuda-*` image it took 18s (measured on two VMs). The `cuda`
shell has Python 3.14.10. The shell builds `constriction` too, and
`python -m alphacompress` imports it, even for `train`. If `nix develop .#cuda`
fails, read the error, and do not guess at a fix. Tell the user.

A script in `runs/` has `runs/` on its path, not the repo root, so run it with
`PYTHONPATH=$PWD`.

Then download the data and train from `~/alphacompress`:

```
nix develop .#cuda --command python scripts/download_enwik8.py
mkdir -p runs
nix develop .#cuda --command python -m alphacompress train 2>&1 | tee runs/train.log
```

Training prints a line every 250 steps and writes `runs/model.pt`. There is no
metrics file, so keep the log with `tee`. `train` uses CUDA when it is
available. `use_deterministic_algorithms(True)` did not raise on the L4
(`PLAN.md`). If it does on another setup, read the error and tell the user.

## 5. Copy results back

Do this before the VM stops. It stops at the cap, 2 hours after it started.
`autoDelete` is on, so deleting the instance deletes its disk too.

```
gcloud compute scp --recurse --zone=ZONE --project=ai-e41b2 \
  $NAME:alphacompress/runs ./runs-from-vm
```

The checkpoint holds CPU tensors, so it loads on the Mac with
`models/checkpoint.py`.

## 6. Setting up from a clean Ubuntu

Needed whenever no image exists, as is the case now. On a VM from the Ubuntu
accelerator image:

```
curl --proto '=https' --tlsv1.2 -L https://nixos.org/nix/install | sh -s -- --daemon
```

Open a new shell, then enable flakes and the Flox cache, which holds the CUDA
torch build:

```
sudo tee -a /etc/nix/nix.conf <<'EOF'
experimental-features = nix-command flakes
extra-substituters = https://cache.flox.dev
extra-trusted-public-keys = flox-cache-public-1:7F4OyH7ZCnFhcze3fJdfyXYLQw/aV7GEed86nQ7IsOs=
EOF
sudo systemctl restart nix-daemon
```

Then do the driver symlinks and the code copy from section 4. The first
`nix develop .#cuda` downloads a lot, and about 4 GiB was reported for alphazero
(not measured here).

## 7. Clean up

- Stopped VMs keep billing for their disk (see Current state for the one left).
  Once an image holds what you need, delete the VM with
  `gcloud compute instances delete NAME --zone=ZONE`. Check that the image is
  `READY` first with `gcloud compute images list --no-standard-images`.
- Delete images you no longer need with `gcloud compute images delete NAME`.
- This project is shared with alphazero. The old `world-model-playground-l4`
  (`g2-standard-96`) in `northamerica-northeast1-b` has a 1 TB disk. It belongs
  to that project, so ask before touching it.
