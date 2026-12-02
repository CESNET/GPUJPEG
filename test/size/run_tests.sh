#!/bin/sh -eu
# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 CESNET, zájmové sdružení právnických osob
#
# This test checks expected size of gradient testcard image JPEG compared
# to already known sizes. The accepted threshold is 3 percent.
#

if [ "${CPPFLAGS-}" = -DNO_JCHUFF ]; then
        exit 100
fi

DIR=$(dirname "$0")
GPUJPEG=${1:-$DIR/../../gpujpegtool}
if [ ! -x "$GPUJPEG" ] && [ -x "$DIR/../../build/gpujpegtool" ]; then
        GPUJPEG=$DIR/../../build/gpujpegtool
fi

. "$DIR/../common.sh" # for magick_compare

run_test() (
        trap 'rm input-1920x1080.gradient.pnm size_test.jpg size_test.pnm' EXIT
        exp_size=${1:?}
        shift
        "$GPUJPEG" "$@" -b -q 90 1920x1080.gradient.tst size_test.jpg 2>&1 | grep Compressed
        act_size=$(wc -c < size_test.jpg)
        diff_perc=$(awk "BEGIN { print int(($act_size-$exp_size)/$exp_size*100.0)}")
        readonly max_perc_diff=3
        if [ "$diff_perc" -ge $max_perc_diff ]; then
                echo "Size is now $act_size B instead of expected $exp_size B,\
 which is $diff_perc% (more than maximal $max_perc_diff%)" 1>&2
                exit 1
        fi
        # ensure decodability
        if ! "$GPUJPEG" -d size_test.jpg size_test.pnm >/dev/null 2>&1; then
                echo "decode failed" >&2
                exit 1
        fi

        magick_compare input-1920x1080.gradient.pnm size_test.pnm '' 50
)

# shellcheck disable=SC2034 # constructed by eval
{
        readonly exp_size_0_0_n=96601
        readonly exp_size_0_0_i=96585
        readonly exp_size_0_8_n=128146
        readonly exp_size_0_8_i=111934
        # optimized
        readonly exp_size_1_0_n=46311
        readonly exp_size_1_0_i=46295
        readonly exp_size_1_8_n=78672
        readonly exp_size_1_8_i=62460
}

for optimal in 0 1; do
        for reset in 0 8; do
                for interleaved in "" "i"; do
                        varname=exp_size_${optimal}_${reset}_${interleaved:-n}
                        eval exp_size=\$$varname
                        interl_opt=${interleaved:+-$interleaved}
                        run_test "$exp_size" -r $reset -Oenc_huff_optimal=$optimal ${interl_opt:+"$interl_opt"}
                done
        done
done
