#!/bin/bash

# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").

# The apt packages install_dependencies.sh adds to a CI runner image, kept as
# .deb files so a job can install them without the Ubuntu mirror. setup-vortex
# caches DIR under a key of the image's package set, the dependency group and
# this script and install_dependencies.sh, so a hit holds the exact packages
# an online install gives that image.
#
#   apt_debs.sh digest                the image's installed package set, as a digest
#   apt_debs.sh snapshot FILE         record the installed packages before an install
#   apt_debs.sh collect FILE DIR      after it, the .debs of every package it added
#                                     or upgraded since FILE, into DIR
#   apt_debs.sh install DIR           install DIR's .debs, offline; fails unless
#                                     every one ends up installed at its version
#
# collect and install run as root.

set -euo pipefail
# One collation for every sort and comm, whoever runs the script (sudo resets
# the locale).
export LC_ALL=C

installed() {
    dpkg-query -W -f '${db:Status-Abbrev} ${Package}:${Architecture}=${Version}\n' \
        | awk '$1 == "ii" { print $2 }' | sort
}

deb_id() {
    dpkg-deb -f "$1" Package Architecture Version \
        | awk -F': ' '{ v[$1] = $2 } END { print v["Package"] ":" v["Architecture"] "=" v["Version"] }'
}

case "${1:-}" in
digest)
    installed | sha256sum | cut -c1-16
    ;;
snapshot)
    installed > "$2"
    ;;
collect)
    before=$2 dir=$3
    rm -rf "$dir"
    mkdir -p "$dir"
    declare -A have
    for f in /var/cache/apt/archives/*.deb; do
        [ -e "$f" ] && have[$(deb_id "$f")]=$f
    done
    missing=0 n=0
    while read -r id; do
        if [ -n "${have[$id]:-}" ]; then
            cp "${have[$id]}" "$dir/"
        else
            # not kept by apt (an image that cleans its archive): fetch it
            pkg=${id%%=*} ver=${id#*=}
            (cd "$dir" && apt-get download -q "$pkg=$ver") || { echo "apt_debs: no .deb for $id" >&2; missing=1; }
        fi
        n=$((n + 1))
    done < <(comm -13 "$before" <(installed))
    [ "$missing" -eq 0 ] || exit 1
    echo "apt_debs: $n packages, $(du -sh "$dir" | cut -f1)"
    ;;
install)
    dir=$2
    shopt -s nullglob
    debs=("$dir"/*.deb)
    [ ${#debs[@]} -gt 0 ] || { echo "apt_debs: no .deb in $dir" >&2; exit 1; }
    # apt fetches a version its lists also hold from the mirror, even when the
    # .deb is given on the command line, unless the file is in its archive.
    cp -f "${debs[@]}" /var/cache/apt/archives/
    DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-download --no-install-recommends "${debs[@]}"
    now=$(installed)
    for f in "${debs[@]}"; do
        id=$(deb_id "$f")
        grep -qxF "$id" <<< "$now" || { echo "apt_debs: $id not installed" >&2; exit 1; }
    done
    echo "apt_debs: ${#debs[@]} packages installed from $dir"
    ;;
*)
    sed -n '/^#   apt_debs/,/^# collect/p' "$0" >&2
    exit 1
    ;;
esac
