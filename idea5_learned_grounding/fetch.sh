#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p local/data
cd local/data
fetch() {
    if [ ! -f "$2" ]; then
        curl -fL --retry 2 --connect-timeout 10 -C - "$1" -o "$2.part"
        unzip -tq "$2.part"
        mv "$2.part" "$2"
    fi
    unzip -noq "$2"
}
fetch 'https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip' frames.zip
fetch 'https://www.mpi-inf.mpg.de/fileadmin/inf/d2/khoreva/davis_text_annotations.zip' text.zip
