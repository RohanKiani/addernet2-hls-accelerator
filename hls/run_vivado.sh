#!/bin/sh
# usage: sh run_vivado.sh v3   (after run_hls.tcl; reports go to vivado_v3/)
# On Windows run it from Git Bash; VIVADO is the Vivado install folder.
VIVADO=${VIVADO:-'C:\Xilinx\Vivado\2019.1'}
V=$1; H=$(cd "$(dirname "$0")" && pwd)
W=$H/vivado_$V; rm -rf $W; mkdir -p $W
cp $H/prj_$V/sol/syn/verilog/* $W/; cp $H/vivado_impl.tcl $W/
cd $W
if command -v cygpath >/dev/null; then
    cmd //c "$VIVADO\\bin\\vivado.bat -mode batch -nojournal -source vivado_impl.tcl" > vivado.log 2>&1
else
    vivado -mode batch -nojournal -source vivado_impl.tcl > vivado.log 2>&1
fi
grep -E "ERROR" vivado.log | head
grep -A3 "WNS(ns)" impl_timing.rpt | tail -1
grep -E "CLB LUTs  |^\| DSPs|Block RAM Tile" impl_util.rpt
