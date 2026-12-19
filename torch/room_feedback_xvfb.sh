#!/bin/bash
# Launch the same Unity scenes through its Linux GLX build on a scheduled CPU node.
set -euo pipefail
: "${SLURM_JOB_ID:?}" "${ROOM_FEEDBACK_GRAPHICS:?}"
prefix="$ROOM_FEEDBACK_GRAPHICS/xserver-glx"
if [[ ! -x "$prefix/bin/Xvfb" ]]; then
    mkdir -p "$ROOM_FEEDBACK_GRAPHICS"
    export CONDA_PKGS_DIRS="$ROOM_FEEDBACK_GRAPHICS/packages"
    "${CONDA_EXE:-conda}" create -y -q -p "$prefix" --override-channels -c conda-forge xorg-xvfb-server xorg-xauth xkeyboard-config
fi
driver="$prefix/lib/dri"
if [[ ! -e "$driver/swrast_dri.so" ]]; then
    for system_dri in /usr/lib/x86_64-linux-gnu/dri /usr/lib64/dri /usr/lib/dri; do
        if [[ -f "$system_dri/swrast_dri.so" && ! -e "$driver" ]]; then ln -s "$system_dri" "$driver"; break; fi
    done
fi
if [[ ! -e "$driver/swrast_dri.so" ]]; then
    export CONDA_PKGS_DIRS="$ROOM_FEEDBACK_GRAPHICS/packages"
    "${CONDA_EXE:-conda}" install -y -q -p "$prefix" --override-channels -c conda-forge mesa-llvmpipe
fi
export PATH="$prefix/bin:$PATH" LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe
export LIBGL_DRIVERS_PATH="$driver"
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" __GLX_VENDOR_LIBRARY_NAME=mesa SDL_AUDIODRIVER=dummy
ulimit -c 0
export LP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
run_dir=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/fixture-glx.XXXXXXXX")
export XAUTHORITY="$run_dir/authority"
touch "$XAUTHORITY"
display_num=$((1000+SLURM_JOB_ID%20000))
export DISPLAY=":$display_num"
openssl rand -hex 16 | awk -v d="$DISPLAY" '{print "add", d, ".", $0}' | xauth -q -f "$XAUTHORITY" source -
echo "Software renderer on ${SLURMD_NODENAME:-$(hostname)}, driver $(readlink -f "$driver/swrast_dri.so")"
Xvfb "$DISPLAY" -screen 0 800x600x24 -nolisten tcp -auth "$XAUTHORITY" +extension GLX +iglx >"$run_dir/xserver.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
for attempt in {1..25}; do
    if ! kill -0 "$server" 2>/dev/null; then cat "$run_dir/xserver.log" >&2; exit 1; fi
    if [[ -S "/tmp/.X11-unix/X$display_num" ]]; then break; fi
    sleep 1
done
"$@" || { status=$?; cat "$run_dir/xserver.log" >&2; tail -n 45 "$XDG_RUNTIME_DIR/fixture-unity.log" >&2 || true; exit "$status"; }
