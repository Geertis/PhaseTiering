#!/usr/bin/env bash
# Materialize 3 diverse real 55-SWE workload disks (JS/TS heavy + Go medium + Go light)
# into /var/tmp/geerties-pt-v35-swe-imgs/ without touching any frozen directory.
set -euo pipefail
OUT=/var/tmp/geerties-pt-v35-swe-imgs
DONOR=/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/dask-5510-compatible.ext4
NS=geerties-pt-v35-pull
mkdir -p "$OUT" "$OUT/oci-mount" "$OUT/disk-mount" "$OUT/runtime-mount"

build_one() {
  local name=$1
  local ref=$2
  local dst="$OUT/${name}.ext4"
  if [[ -s "$dst" ]]; then
    echo "[skip] $dst already exists"
    return 0
  fi
  echo "[pull] $name ($ref) ..."
  ctr --namespace "$NS" images pull --local --platform linux/amd64 "$ref" >/dev/null
  local digest
  digest=$(ctr --namespace "$NS" images list | awk -v img="$ref" '$1==img {print $3}')
  ctr --namespace "$NS" content get "$digest" > "$OUT/manifest.json"
  local cfg
  cfg=$(python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); print(m["config"]["digest"] if "config" in m else next(x["digest"] for x in m["manifests"] if x["platform"]["architecture"]=="amd64" and x["platform"]["os"]=="linux"))' "$OUT/manifest.json")
  ctr --namespace "$NS" content get "$cfg" > "$OUT/config.json"
  if inner=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["config"]["digest"])' "$OUT/config.json" 2>/dev/null); then
    ctr --namespace "$NS" content get "$inner" > "$OUT/config.json"
  fi
  local chain
  chain=$(python3 -c 'import hashlib,json,sys; ids=json.load(open(sys.argv[1]))["rootfs"]["diff_ids"]; c=ids[0];
for d in ids[1:]: c="sha256:"+hashlib.sha256(f"{c} {d}".encode()).hexdigest()
print(c)' "$OUT/config.json")
  local view="v35-view-${name}-$$"
  ctr --namespace "$NS" snapshots view --mounts "$view" "$chain" > "$OUT/view.json"
  python3 - "$OUT/view.json" "$OUT/oci-mount" <<'PY'
import json, subprocess, sys
[m] = json.load(open(sys.argv[1]))
opts = ",".join([*m["Options"], "ro", "nodev", "nosuid", "noexec"])
subprocess.run(["mount", "-t", m["Type"], "-o", opts, m["Source"], sys.argv[2]], check=True)
PY
  local used size tmp
  used=$(du -sx --block-size=1 "$OUT/oci-mount" | cut -f1)
  size=$(( (used + used / 3 + 4*1024**3) / 1048576 + 1 ))
  tmp="$OUT/${name}.ext4.tmp"
  rm -f "$tmp"
  truncate -s "${size}M" "$tmp"
  mkfs.ext4 -q -F -m 0 -d "$OUT/oci-mount" "$tmp"
  mount -o loop,nodev,nosuid,noexec "$tmp" "$OUT/disk-mount"
  mount -o loop,ro,noload,nodev,nosuid,noexec "$DONOR" "$OUT/runtime-mount"
  mkdir -p "$OUT/disk-mount/ptbench-runtime"
  tar -C "$OUT/runtime-mount/opt/conda" --exclude='./pkgs' --exclude='./envs' -cf - . | tar -C "$OUT/disk-mount/ptbench-runtime" -xf -
  python3 - "$OUT/config.json" "$OUT/disk-mount/ptbench-runtime/env.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
json.dump(c["config"].get("Env") or [], open(sys.argv[2], "w"))
PY
  umount "$OUT/disk-mount"
  umount "$OUT/runtime-mount"
  umount "$OUT/oci-mount"
  ctr --namespace "$NS" snapshots rm "$view" >/dev/null 2>&1 || true
  ctr --namespace "$NS" images rm "$ref" >/dev/null 2>&1 || true
  mv -f "$tmp" "$dst"
  rm -f "$OUT/manifest.json" "$OUT/config.json" "$OUT/view.json"
  echo "[done] $dst ($(du -sh "$dst" | cut -f1))"
}

build_one happy-dom-824 swr.cn-north-4.myhuaweicloud.com/kunpeng-ai/swerebench-x86-capricorn86-happy-dom:v1.0.0
build_one datree-401 swr.cn-north-4.myhuaweicloud.com/kunpeng-ai/swerebench-x86-datreeio-datree:401-799d634
build_one go-ceph-889 swr.cn-north-4.myhuaweicloud.com/kunpeng-ai/swerebench-x86-ceph-go-ceph:v1.0.0
rmdir "$OUT/oci-mount" "$OUT/disk-mount" "$OUT/runtime-mount" 2>/dev/null || true
ls -lh "$OUT"
