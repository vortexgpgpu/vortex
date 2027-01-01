# Copyright © 2019-2023
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Per-SLR floorplan for Vortex on SSI (multi-SLR) Alveo devices.
#
# Purpose. Vivado's automatic SSI partitioner minimizes inter-SLR wire count
# (SLLs). It does NOT spread logic to relieve routing congestion; a wire-minimal
# partition can still pack one SLR dense enough to reach congestion level 7 and
# fail to route. This floorplan exists for the one case the automatic flow will
# not handle: deliberately distributing large, tightly-connected blocks across
# SLRs to stay under a per-SLR fill ceiling, trading a few extra SLLs for
# routability.
#
# Contract. The floorplan is applied only when asked for (USE_SLR_PBLOCKS=1),
# and once asked for it is applied or the run stops: if the atom model does not
# reconcile against the netlist, no ceiling-legal assignment exists, or the
# SLR crossings exceed the SLLs, the hook raises an error. Handing the design to
# the automatic partitioner instead would only surface as a routing failure
# hours later. The stop's reason is also written to slr_floorplan.verdict in
# the run directory: the same netlist stops the same way, so a build flow
# reads it as a failure that a resume would only repeat.
#
# Capacity model. Every resource an SLR can run out of is budgeted, not just
# LUTs: a Vortex socket is DSP-dense (FPU + tensor cores) and cache-dense
# (BRAM), so a LUT-balanced partition can still overflow an SLR's DSP or BRAM
# columns and fail placement. An atom fits an SLR only if it has headroom in
# ALL of LUT, BRAM, DSP and URAM.
#   LUT  : LUT primitives            vs SLICE sites x 8
#   BRAM : RAMB18 equivalents        vs RAMB18 sites (a RAMB36/FIFO36 = 2)
#   DSP  : DSP primitives            vs DSP sites
#   URAM : URAM primitives           vs URAM sites
# Soft logic gets the lower ceiling: LUT fill is what drives routing congestion,
# whereas hard blocks sit in fixed columns and only need to be placeable, so
# they are allowed to run closer to full.
#
# Controls (environment):
#   USE_SLR_PBLOCKS=1            apply the floorplan (default: off — Vivado's own
#                                 SSI partitioner runs unless a design is known to
#                                 need spreading, and a floorplan can only hurt a
#                                 design that already places and routes)
#   SLR_PBLOCKS_FILL_CEILING=f   per-SLR LUT fill cap, 0..1 of the kernel's share,
#                                 in the LUTs of the netlist before opt_design
#                                 (default 0.67: that netlist counts about 1.12x
#                                 the placed LUTs, and placed CLB fill runs about
#                                 1.4x placed LUT fill, so an SLR stays near 85 %
#                                 CLB)
#   SLR_PBLOCKS_HARD_CEILING=f   per-SLR BRAM/DSP/URAM fill cap, 0..1 (default 0.95)
#   SLR_PBLOCKS_ANCHOR=i         index of the anchor SLR (default: the middle one)
#   SLR_PBLOCKS_MEMORY=i         index of the SLR that holds the platform's memory
#                                 ports, where the memory path is pinned (default 0,
#                                 the HBM SLR of the U55C)
#   SLR_PBLOCKS_FORCE=1          apply even if a guardrail rejects (debug only)
#
# Binning model:
#   anchor SLR (the middle one) : globally-shared blocks — l2cache, l3cache, the
#                                 shared control units (kmu, gbar) that fan out
#                                 register-bounded to every core, and the rest of
#                                 each cluster's glue (arbiters, links). Every
#                                 compute atom talks to these, and only the
#                                 middle SLR is adjacent to every other SLR.
#   compute atoms (bin-packed)  : one atom per socket, whole (its cores, L1s and
#                                 extension units, so no path inside it crosses
#                                 an SLR); the cluster's graphics
#                                 block whole (geometry, raster, OM and their
#                                 caches), so a unit added to it is placed with
#                                 it; and each other extension core BUNDLED WITH
#                                 ITS PRIVATE CACHE (tex+tcache, rtu+rtcache,
#                                 dxa) so a wide core<->cache bus is never split
#                                 across a boundary.
# Atoms are packed worst-resource-first, best-fit: each goes to the legal SLR
# whose worst resource ends up lowest. "Worst resource" is the largest fraction
# an atom would consume of the tightest SLR's supply of any ONE resource —
# ordering on LUTs alone defers a DSP-dense atom until the DSP columns are gone,
# and first-fit packs the design into a corner once the anchor has claimed one
# SLR's BRAM.
#
# The memory path between the L2 and the platform's memory ports (write
# response, data and bank adapters, AXI gates) is pinned to the memory SLR,
# beside the platform's HBM logic, so the L2's one crossing toward memory runs
# between regions.
#
# Logic the platform already placed in an SLR's pblock (the HBM path in the
# memory SLR) is charged to that SLR before any atom is packed.
#
# SLR crossings. Module interfaces are registered by their owner (V-IF-2), so a
# net between two blocks placed on adjacent SLRs runs from a flip-flop to
# flip-flops. Those registers are marked USER_SLL_REG, which places them in the
# Laguna TX/RX flops at the boundary: the crossing costs no fabric routing on
# either side and no added latency. The TX flops are spread over the
# boundary's Laguna columns, round-robin by control set, a site's worth at a
# time, so no column carries a whole bus. The crossing count per boundary is
# checked against its SLLs, and every crossing whose endpoint is not a
# flip-flop data pin (an interface V-IF-2 leaves unregistered, such as a
# ready) is listed with its fanout in slr_crossings.rpt.

# Resources budgeted, in report order. LUT is soft logic; the rest are hard
# blocks and share the hard-block ceiling.
set ::SLR_RES {LUT BRAM DSP URAM}

# The file a floorplan stop leaves in the run directory, holding its reason.
set ::SLR_VERDICT slr_floorplan.verdict

# LUTs of the netlist before opt_design per placed LUT, measured on the U55C
# flat image (222.9k against 199.6k per socket): the printout's placed estimate.
set ::SLR_PREOPT_LUT_RATIO 1.12

# A crossing net with more loads than this is a broadcast (reset, flush): it
# takes an SLL but cannot sit in a Laguna flop pair, and is counted apart.
set ::SLR_BROADCAST_FANOUT 64

# Escape regex metacharacters in a literal hierarchical name so it can anchor a
# child get_cells -regexp query.
proc slr_re_escape {s} {
    return [string map {\\ \\\\ . \\. \[ \\\[ \] \\\] ( \\( ) \\) + \\+ * \\* ? \\? ^ \\^ $ \\$ | \\| \{ \\\{ \} \\\}} $s]
}

# Number of names in a pre-collected list that lie under a hierarchical prefix.
proc slr_under {names prefix} {
    set p "${prefix}/"
    set n 0
    foreach c $names {
        if {[string first $p $c] == 0} { incr n }
    }
    return $n
}

# Footprint of a hierarchical cell as {LUT BRAM DSP URAM}.
# LUTs are counted with a hierarchical query (there are too many to pre-collect);
# hard blocks are attributed from lists gathered once, since there are only a few
# thousand of them and a query per cell per resource would dominate runtime.
proc slr_foot {cell} {
    if {$cell eq ""} { return {0 0 0 0} }
    set p [get_property NAME $cell]
    set lut [llength [get_cells -quiet -hierarchical \
        -filter "PRIMITIVE_SUBGROUP == LUT && NAME =~ {${p}/*}"]]
    set bram [expr {2 * [slr_under $::SLR_B36 $p] + [slr_under $::SLR_B18 $p]}]
    return [list $lut $bram [slr_under $::SLR_DSP $p] [slr_under $::SLR_URAM $p]]
}

proc slr_foot_add {a b} {
    set r {}
    foreach x $a y $b { lappend r [expr {$x + $y}] }
    return $r
}

# Render a {LUT BRAM DSP URAM} footprint for the log.
proc slr_fmt {foot} {
    set out {}
    set i 0
    foreach r $::SLR_RES {
        lappend out "$r [lindex $foot $i]"
        incr i
    }
    return [join $out ", "]
}

# A guardrail failed: stop the run (the floorplan was asked for), unless
# SLR_PBLOCKS_FORCE=1 asks to go on regardless.
proc slr_fail {msg} {
    puts "SLR-PBLOCKS: $msg"
    if {$::SLR_FORCE} {
        puts "SLR-PBLOCKS: SLR_PBLOCKS_FORCE=1: going on regardless (debug only)."
        return
    }
    set f [open $::SLR_VERDICT w]
    puts $f $msg
    close $f
    error "SLR-PBLOCKS: $msg USE_SLR_PBLOCKS=1 asked for a floorplan, so the run stops here rather than fall back to the automatic SSI partitioner."
}

# Record a cell as claimed by an atom or the anchor, with its footprint.
proc slr_claim {cell foot} {
    set ::SLR_CLAIMED([get_property NAME $cell]) $foot
}

# True if a hierarchical name is a claimed cell or lies under one.
proc slr_is_claimed {name} {
    foreach k [array names ::SLR_CLAIMED] {
        if {$name eq $k || [string first "${k}/" $name] == 0} { return 1 }
    }
    return 0
}

# The cluster's hierarchical children that no atom claims and that hold more
# than `frac` of its LUTs, as {name lut} pairs (largest first).
proc slr_unclaimed {cl cl_total frac} {
    current_instance -quiet
    current_instance -quiet $cl
    set kids [get_cells -quiet -filter {IS_PRIMITIVE == 0}]
    current_instance -quiet
    set out {}
    foreach k $kids {
        set n [get_property NAME $k]
        if {[slr_is_claimed $n]} { continue }
        set lut [lindex [slr_foot $k] 0]
        foreach c [array names ::SLR_CLAIMED] {
            if {[string first "${n}/" $c] == 0} { incr lut -[lindex $::SLR_CLAIMED($c) 0] }
        }
        if {$lut > $frac * $cl_total} { lappend out [list $n $lut] }
    }
    return [lsort -integer -index 1 -decreasing $out]
}

# The pblock that holds an SLR's share of the design: the platform's own
# dynamic-region pblock for that SLR when it has one (the static shell owns the
# rest of the SLR), else a pblock spanning the SLR.
proc slr_pblock_of {slr} {
    set nm [get_property NAME $slr]
    set pb [get_pblocks -quiet "pblock_dynamic_${nm}"]
    if {$pb ne ""} { return $pb }
    set pb [get_pblocks -quiet "pb_slr_${nm}"]
    if {$pb eq ""} {
        set pb [create_pblock "pb_slr_${nm}"]
        resize_pblock $pb -add $slr
    }
    return $pb
}

# SLLs across the boundary above SLR index i: the device's own count if it
# reports one, else the Laguna sites on each side (6 SLLs each) shared among
# that SLR's boundaries.
proc slr_sll_capacity {slrs i} {
    set lo [lindex $slrs $i]
    set hi [lindex $slrs [expr {$i + 1}]]
    set n [get_property -quiet NUM_TOP_SLLS $lo]
    if {$n ne "" && $n > 0} { return $n }
    set last [expr {[llength $slrs] - 1}]
    set best 0
    foreach s [list $lo $hi] idx [list $i [expr {$i + 1}]] {
        set nb [expr {($idx == 0 || $idx == $last) ? 1 : 2}]
        set c [expr {6 * [llength [get_sites -quiet -of_objects $s -filter {SITE_TYPE == LAGUNA}]] / $nb}]
        if {$best == 0 || $c < $best} { set best $c }
    }
    return $best
}

# Index of the region (atom or anchor) a leaf cell is or lies in, or -1.
proc slr_region_of {name} {
    set i 0
    foreach prefixes $::SLR_REGION_PREFIXES {
        foreach p $prefixes {
            if {$name eq $p || [string first "${p}/" $name] == 0} { return $i }
        }
        incr i
    }
    return -1
}

proc slr_is_ff {ref} { return [string match {FD[CPRS]E} $ref] }

# Free Laguna sites of SLR index s on its edge toward SLR index t, as a dict
# column X -> sites. An end SLR has Laguna on one edge only; a middle SLR's
# sites split at the midpoint of all its Laguna rows. Sites are taken from the
# platform's reconfigurable region (pblock_dynamic_region, which the kernel's
# logic may not leave), and from the SLR's platform pblock when it holds
# Laguna, so none belongs to the static shell.
proc slr_laguna_columns {slrs s t} {
    set slr [lindex $slrs $s]
    set ys {}
    foreach x [get_sites -quiet -of_objects $slr -filter {SITE_TYPE == LAGUNA}] {
        if {[regexp {LAGUNA_X(\d+)Y(\d+)} [get_property NAME $x] -> cx cy]} { lappend ys $cy }
    }
    if {[llength $ys] == 0} { return {} }
    set ys [lsort -integer $ys]
    set mid [expr {([lindex $ys 0] + [lindex $ys end]) / 2.0}]
    set sites [get_sites -quiet -of_objects $slr -filter {SITE_TYPE == LAGUNA && IS_USED == 0}]
    foreach {name strict} [list pblock_dynamic_region 1 "pblock_dynamic_[get_property NAME $slr]" 0] {
        set pb [get_pblocks -quiet $name]
        if {$pb eq ""} { continue }
        set inpb [get_sites -quiet -of_objects $pb -filter {SITE_TYPE == LAGUNA}]
        if {!$strict && [llength $inpb] == 0} { continue }
        array unset member
        array set member {}
        foreach x $inpb { set member([get_property NAME $x]) 1 }
        set keep {}
        foreach x $sites { if {[info exists member([get_property NAME $x])]} { lappend keep $x } }
        set sites $keep
    }
    set last [expr {[llength $slrs] - 1}]
    set cols [dict create]
    foreach x $sites {
        if {![regexp {LAGUNA_X(\d+)Y(\d+)} [get_property NAME $x] -> cx cy]} { continue }
        if {$s != 0 && $s != $last && (($t > $s) != ($cy > $mid))} { continue }
        dict lappend cols $cx $x
    }
    return $cols
}

# The control set of a flip-flop: its clock, enable and set/reset nets.
proc slr_control_set {cell} {
    set key {}
    foreach f {{REF_PIN_NAME == C} {REF_PIN_NAME == CE}
               {REF_PIN_NAME == R || REF_PIN_NAME == S || REF_PIN_NAME == CLR || REF_PIN_NAME == PRE}} {
        lappend key [get_property -quiet NAME [get_nets -quiet -of_objects [get_pins -quiet -of_objects $cell -filter $f]]]
    }
    return [join $key |]
}

# Place the TX flops of each boundary direction in its Laguna columns:
# flops sharing a control set fill a site together, and sites are taken from
# the columns in turn, so a bus spreads over the whole boundary. tx is a list
# of {cell source_slr_index dest_slr_index}.
proc slr_laguna_assign {slrs tx} {
    set groups [dict create]
    foreach e $tx {
        lassign $e c s t
        dict lappend groups "$s,$t" $c
    }
    dict for {dir cells} $groups {
        lassign [split $dir ,] s t
        set from [get_property NAME [lindex $slrs $s]]
        set to [get_property NAME [lindex $slrs $t]]
        set cols [slr_laguna_columns $slrs $s $t]
        if {[dict size $cols] == 0} {
            slr_fail "REJECT — no free Laguna site on $from toward $to."
            return
        }
        set xs [lsort -integer [dict keys $cols]]
        # The TX flop BELs of a Laguna site; a flop left to the placer inside
        # a LOCed site may land on an RX BEL, so each gets its BEL.
        set bels {}
        foreach b [get_bels -quiet -of_objects [lindex [dict get $cols [lindex $xs 0]] 0] -filter {NAME =~ */TX_REG*}] {
            lappend bels [lindex [split [get_property NAME $b] /] end]
        }
        set bels [lsort -dictionary $bels]
        # An SLL joins TX_REGn of a site to RX_REGn of its pair in the other
        # SLR, and either end may drive it: the two directions of a boundary
        # take different halves of the BELs, so neither drives a wire the
        # other uses. That halves a direction's capacity (3 TX flops a site,
        # 360 a column); tracking each SLL pair would keep all 6.
        set half [expr {[llength $bels] / 2}]
        if {$t > $s} {
            set bels [lrange $bels 0 [expr {$half - 1}]]
        } else {
            set bels [lrange $bels $half end]
        }
        set per_site [llength $bels]
        if {$per_site == 0} {
            slr_fail "REJECT — no TX flop BEL found in the Laguna sites of $from."
            return
        }
        set sets [dict create]
        foreach c $cells { dict lappend sets [slr_control_set $c] $c }
        foreach x $xs { set next($x) 0 ; set used($x) 0 }
        set ci 0
        set placed 0
        dict for {cs members} $sets {
            for {set i 0} {$i < [llength $members]} {incr i $per_site} {
                set chunk [lrange $members $i [expr {$i + $per_site - 1}]]
                set site ""
                for {set k 0} {$k < [llength $xs]} {incr k} {
                    set x [lindex $xs [expr {($ci + $k) % [llength $xs]}]]
                    set col [dict get $cols $x]
                    if {$next($x) < [llength $col]} {
                        set site [lindex $col $next($x)]
                        incr next($x)
                        incr used($x) [llength $chunk]
                        set ci [expr {($ci + $k + 1) % [llength $xs]}]
                        break
                    }
                }
                if {$site eq ""} {
                    slr_fail "REJECT — $from has too few free Laguna sites toward $to for [llength $cells] TX flop(s)."
                    return
                }
                set where {}
                foreach c $chunk b [lrange $bels 0 [expr {[llength $chunk] - 1}]] {
                    lappend where $c "[get_property NAME $site]/$b"
                }
                place_cell $where
                incr placed [llength $chunk]
            }
        }
        set line {}
        foreach x $xs { lappend line "X$x [expr {$used($x)}]/[expr {$per_site * [llength [dict get $cols $x]]}]" }
        puts "SLR-PBLOCKS: Laguna $from->$to : $placed TX flop(s), [dict size $sets] control set(s), per column: [join $line {, }]"
    }
}

# The largest fanout among the nets the LUT loads of a crossing drive: where a
# combinational crossing ends up (a wide enable shows here).
proc slr_downstream_fanout {loads} {
    set m 0
    foreach p $loads {
        set lc [get_cells -quiet -of_objects $p]
        if {[get_property -quiet PRIMITIVE_GROUP $lc] ne "LUT"} { continue }
        foreach n [get_nets -quiet -of_objects [get_pins -quiet -of_objects $lc -filter {DIRECTION == OUT}]] {
            set f [expr {[get_property -quiet FLAT_PIN_COUNT $n] - 1}]
            if {$f > $m} { set m $f }
        }
    }
    return $m
}

# Find the nets between regions on different SLRs, mark their flip-flop
# endpoints USER_SLL_REG and spread the TX flops over the Laguna columns, check
# the count per boundary against its SLLs (with the nets from logic no pblock
# holds that reach two SLRs), and write every crossing with a non-flip-flop
# endpoint and every net crossing two boundaries to slr_crossings.rpt.
# regions: {label slr_index {cell ...}} per atom and the anchor.
# A net crossing two boundaries, prefixed with its class: slow-control when its
# net, driver or load names a reset or a DCR (set before a kernel runs, so a
# multicycle or false path may cover it), else datapath (it needs a relay
# register in the middle SLR). A name match only: a datapath net named so
# passes as control, so the list is read before the class is trusted.
proc slr_hop_class {hop} {
    if {[regexp -nocase {reset|(^|[/_.])rst|dcr} $hop]} { return "slow-control $hop" }
    return "datapath $hop"
}

proc slr_crossings {slrs regions} {
    set nslr [llength $slrs]
    set ::SLR_REGION_PREFIXES {}
    foreach r $regions {
        set ps {}
        foreach c [lindex $r 2] { lappend ps [get_property NAME $c] }
        lappend ::SLR_REGION_PREFIXES $ps
    }
    for {set b 0} {$b < $nslr - 1} {incr b} { set cross($b) 0 }
    set two_hop 0
    set hops {}
    set broadcast 0
    set to_glue 0
    set gaps {}
    set tx {}
    set rx {}
    array set seen {}

    set ri 0
    foreach r $regions {
        lassign $r label sidx cells
        foreach c $cells {
            set opins [get_pins -quiet -of_objects $c -filter {DIRECTION == OUT}]
            if {[llength $opins] == 0} { continue }
            foreach n [get_nets -quiet -boundary_type upper -of_objects $opins] {
                set lp [get_pins -quiet -leaf -of_objects $n]
                if {[llength $lp] < 2} { continue }
                set drv {}
                set loads {}
                set lnames {}
                foreach p $lp nm [get_property NAME $lp] d [get_property DIRECTION $lp] \
                        clk [get_property -quiet IS_CLOCK $lp] {
                    if {$d eq "OUT"} {
                        set drv $p
                    } elseif {$clk ne "1"} {
                        lappend loads $p
                        lappend lnames [string range $nm 0 [expr {[string last / $nm] - 1}]]
                    }
                }
                if {$drv eq "" || [llength $loads] == 0} { continue }
                set dname [get_property NAME $drv]
                if {[info exists seen($dname)]} { continue }
                set seen($dname) 1
                set dcell [get_cells -quiet -of_objects $drv]
                if {[slr_region_of [get_property NAME $dcell]] != $ri} { continue }
                set dref [get_property REF_NAME $dcell]
                if {[string match {BUFG*} $dref] || $dref eq "GND" || $dref eq "VCC"} { continue }

                # Loads by SLR: the other SLRs this net reaches, and whether it
                # also stays local or leaves for logic no pblock holds.
                array unset remote
                set local 0
                foreach p $loads lcn $lnames {
                    set lr [slr_region_of $lcn]
                    if {$lr < 0} { incr to_glue ; set local 1 ; continue }
                    set ls [lindex [lindex $regions $lr] 1]
                    if {$ls == $sidx} { set local 1 } else { lappend remote($ls) $p }
                }
                if {[array size remote] == 0} { continue }
                set fan [llength $loads]
                foreach ls [array names remote] {
                    set lo [expr {min($ls, $sidx)}]
                    set hi [expr {max($ls, $sidx)}]
                    for {set b $lo} {$b < $hi} {incr b} { incr cross($b) }
                    if {$hi - $lo > 1} {
                        incr two_hop
                        lappend hops [slr_hop_class "[get_property NAME $n] : $dname -> [get_property NAME [lindex $remote($ls) 0]]"]
                        continue
                    }
                    if {$fan > $::SLR_BROADCAST_FANOUT} { incr broadcast ; continue }
                    set ok_drv [slr_is_ff $dref]
                    set rloads $remote($ls)
                    set bad {}
                    foreach p $rloads {
                        set lref [get_property REF_NAME [get_cells -quiet -of_objects $p]]
                        set pin [get_property REF_PIN_NAME $p]
                        if {![slr_is_ff $lref] || $pin ne "D"} { lappend bad "[get_property NAME $p] ($lref.$pin)" }
                    }
                    if {!$ok_drv || [llength $bad]} {
                        set down [slr_downstream_fanout $rloads]
                        set what [expr {$ok_drv ? "" : " not a flip-flop"}]
                        set to [expr {[llength $bad] ? " -> [join [lrange $bad 0 2] {, }][expr {[llength $bad] > 3 ? { ...} : {}}]" : ""}]
                        lappend gaps [list $down "[get_property NAME $n] fanout $fan, downstream fanout $down : $dname ($dref)$what$to"]
                    }
                    # One end of an SLL may sit in a Laguna flop, not both: the
                    # driver when it drives only the SLL (TX), else the load
                    # when it is the SLL's only load (RX).
                    if {$ok_drv && !$local && [array size remote] == 1} {
                        lappend tx [list $dcell $sidx $ls]
                    } elseif {![llength $bad] && $fan == 1} {
                        lappend rx [get_cells -quiet -of_objects [lindex $rloads 0]]
                    }
                }
            }
        }
        incr ri
    }

    # Nets that logic no pblock holds drives into the regions. The driver's
    # SLR is the placer's choice, but a net whose loads sit on two SLRs
    # crosses every boundary between them wherever its driver lands.
    set from_glue 0
    set glue_cross 0
    foreach r $regions {
        foreach c [lindex $r 2] {
            set ipins [get_pins -quiet -of_objects $c -filter {DIRECTION == IN}]
            if {[llength $ipins] == 0} { continue }
            foreach n [get_nets -quiet -boundary_type upper -of_objects $ipins] {
                set lp [get_pins -quiet -leaf -of_objects $n]
                set drv [lindex [filter -quiet $lp {DIRECTION == OUT}] 0]
                if {$drv eq ""} { continue }
                set dname [get_property NAME $drv]
                if {[info exists seen($dname)]} { continue }
                set seen($dname) 1
                set dcell [get_cells -quiet -of_objects $drv]
                if {[slr_region_of [get_property NAME $dcell]] >= 0} { continue }
                set dref [get_property REF_NAME $dcell]
                if {[string match {BUFG*} $dref] || $dref eq "GND" || $dref eq "VCC"} { continue }
                set lo $nslr
                set hi -1
                set far {}
                foreach p [filter -quiet $lp {DIRECTION == IN && IS_CLOCK != 1}] {
                    set nm [get_property NAME $p]
                    set lr [slr_region_of [string range $nm 0 [expr {[string last / $nm] - 1}]]]
                    if {$lr < 0} { continue }
                    set ls [lindex [lindex $regions $lr] 1]
                    if {$ls < $lo} { set lo $ls }
                    if {$ls > $hi} { set hi $ls ; set far $p }
                }
                if {$hi < 0} { continue }
                incr from_glue
                if {$hi == $lo} { continue }
                incr glue_cross
                for {set b $lo} {$b < $hi} {incr b} { incr cross($b) }
                if {$hi - $lo > 1} {
                    incr two_hop
                    lappend hops [slr_hop_class "[get_property NAME $n] : $dname (in no pblock) -> [get_property NAME $far]"]
                }
            }
        }
    }

    set txc {}
    foreach e $tx { lappend txc [lindex $e 0] }
    if {[llength $txc]} { set_property USER_SLL_REG TRUE $txc }
    if {[llength $rx]} { set_property USER_SLL_REG TRUE $rx }
    slr_laguna_assign $slrs $tx

    set gaps [lsort -integer -index 0 -decreasing $gaps]
    set rpt [open "slr_crossings.rpt" w]
    puts $rpt "# SLR crossings whose endpoint is not a flip-flop data pin (V-IF-2 gaps), widest downstream fanout first"
    foreach g $gaps { puts $rpt [lindex $g 1] }
    puts $rpt "# Nets that cross two SLR boundaries: class net : driver -> a load two SLRs away"
    foreach h $hops { puts $rpt $h }
    close $rpt

    set over 0
    for {set b 0} {$b < $nslr - 1} {incr b} {
        set cap [slr_sll_capacity $slrs $b]
        set lo [get_property NAME [lindex $slrs $b]]
        set hi [get_property NAME [lindex $slrs [expr {$b + 1}]]]
        puts [format "SLR-PBLOCKS: crossings %s-%s : %d nets / %d SLLs = %.1f%%" \
            $lo $hi $cross($b) $cap [expr {$cap > 0 ? 100.0 * $cross($b) / $cap : 0.0}]]
        if {$cap == 0 || $cross($b) > $cap} { set over 1 }
    }
    puts "SLR-PBLOCKS: USER_SLL_REG on [llength $txc] TX and [llength $rx] RX flip-flop(s)"
    puts "SLR-PBLOCKS: $from_glue net(s) from logic no pblock holds reach the regions; the $glue_cross reaching two or more SLRs are in the crossings"
    set datapath [llength [lsearch -all $hops "datapath *"]]
    puts "SLR-PBLOCKS: $two_hop net(s) cross two boundaries ([expr {$two_hop - $datapath}] slow-control, $datapath datapath), $broadcast broadcast net(s) over $::SLR_BROADCAST_FANOUT loads, $to_glue load(s) in logic no pblock holds"
    foreach h [lrange $hops 0 19] { puts "SLR-PBLOCKS:   two boundaries: $h" }
    if {[llength $hops] > 20} { puts "SLR-PBLOCKS:   ... [expr {[llength $hops] - 20}] more crossing two boundaries in slr_crossings.rpt" }
    puts "SLR-PBLOCKS: [llength $gaps] crossing(s) with an endpoint that is not a flip-flop data pin (slr_crossings.rpt)"
    foreach g [lrange $gaps 0 49] { puts "SLR-PBLOCKS:   [lindex $g 1]" }
    if {[llength $gaps] > 50} { puts "SLR-PBLOCKS:   ... [expr {[llength $gaps] - 50}] more in slr_crossings.rpt" }
    if {$over} {
        slr_fail "REJECT — the SLR crossings exceed a boundary's SLLs."
    }
}

proc slr_pblocks_run {} {
    # -- gate --
    if {!([info exists ::env(USE_SLR_PBLOCKS)] && $::env(USE_SLR_PBLOCKS) eq "1")} {
        return
    }
    set ceil 0.67
    if {[info exists ::env(SLR_PBLOCKS_FILL_CEILING)]} {
        set ceil $::env(SLR_PBLOCKS_FILL_CEILING)
    }
    set hceil 0.95
    if {[info exists ::env(SLR_PBLOCKS_HARD_CEILING)]} {
        set hceil $::env(SLR_PBLOCKS_HARD_CEILING)
    }
    array set CEIL {}
    foreach r $::SLR_RES {
        set CEIL($r) [expr {$r eq "LUT" ? $ceil : $hceil}]
    }
    file delete -force $::SLR_VERDICT
    set ::SLR_FORCE [expr {[info exists ::env(SLR_PBLOCKS_FORCE)] && $::env(SLR_PBLOCKS_FORCE) eq "1"}]
    array unset ::SLR_CLAIMED
    array set ::SLR_CLAIMED {}

    set slrs [lsort [get_slrs]]
    set nslr [llength $slrs]
    if {$nslr < 2} {
        puts "SLR-PBLOCKS: device has $nslr SLR(s); floorplan skipped"
        return
    }

    # ---- capacity model: real RM-usable sites per SLR, per resource ----
    # Use the platform's own dynamic-region pblock, not raw SLR site counts. The
    # static shell occupies part of each SLR; raw counts over-estimate by ~14%.
    array set CAP {}
    foreach slr $slrs {
        set nm [get_property NAME $slr]
        set src [get_pblocks -quiet "pblock_dynamic_${nm}"]
        if {$src eq "" || [llength [get_sites -quiet -of_objects $src -filter {SITE_TYPE =~ SLICE*}]] == 0} {
            set src $slr
        }
        set CAP($nm,LUT)  [expr {[llength [get_sites -quiet -of_objects $src -filter {SITE_TYPE =~ SLICE*}]] * 8}]
        set CAP($nm,BRAM) [llength [get_sites -quiet -of_objects $src -filter {SITE_TYPE =~ RAMB18*}]]
        set CAP($nm,DSP)  [llength [get_sites -quiet -of_objects $src -filter {SITE_TYPE =~ DSP*}]]
        set CAP($nm,URAM) [llength [get_sites -quiet -of_objects $src -filter {SITE_TYPE =~ URAM*}]]
    }

    # ---- hard-block inventory, gathered once ----
    set ::SLR_B36  [get_cells -quiet -hierarchical -filter {REF_NAME =~ RAMB36* || REF_NAME =~ FIFO36*}]
    set ::SLR_B18  [get_cells -quiet -hierarchical -filter {REF_NAME =~ RAMB18* || REF_NAME =~ FIFO18*}]
    # Before opt_design a DSP48E2 is a macro of internal DSP_* primitives: the
    # macro is the one site it takes.
    set ::SLR_DSP  [get_cells -quiet -hierarchical -filter {REF_NAME =~ DSP* && PRIMITIVE_LEVEL != INTERNAL}]
    set ::SLR_URAM [get_cells -quiet -hierarchical -filter {REF_NAME =~ URAM*}]

    proc cells_re {re} { return [get_cells -quiet -hierarchical -regexp $re] }

    # ---- collect atoms ----
    # Compute atoms: {label foot {cell ...}}.  Anchor: shared caches/controls.
    set atoms  {}
    set anchor_cells {}
    set anchor_foot {0 0 0 0}
    # An l2 is matched both here and by the per-cluster sweep below; a cell may
    # only be counted into the anchor once or its footprint is doubled.
    array set anchor_seen {}

    # Globally-shared blocks -> anchor.
    foreach re {{.*/l3cache} {.*/l2cache} {.*/kmu} {.*/gbar_unit}} {
        foreach c [cells_re $re] {
            set n [get_property NAME $c]
            if {[info exists anchor_seen($n)]} { continue }
            set anchor_seen($n) 1
            set f [slr_foot $c]
            slr_claim $c $f
            lappend anchor_cells $c
            set anchor_foot [slr_foot_add $anchor_foot $f]
        }
    }

    # Per-cluster reconciliation: everything sizeable inside a cluster must be
    # captured by an atom or a cluster cache. If it is not, the atom model is
    # stale (RTL changed) and we must NOT floorplan on a partial view.
    #
    set clusters [cells_re {.*/g_clusters\[[0-9]+\]\.cluster}]
    if {[llength $clusters] == 0} {
        # Non-clustered top (single cluster inlined): treat vortex as one region.
        set clusters [cells_re {.*/(Vortex|vortex)$}]
    }

    set reconcile_ok 1
    set unclaimed_report {}
    foreach cl $clusters {
        set clp [get_property NAME $cl]
        set cl_total [lindex [slr_foot $cl] 0]
        set acc 0

        # sockets, whole.
        foreach s [cells_re "[slr_re_escape $clp]/g_sockets(\\\[\[0-9\]+\\\]\\.|_\[0-9\]+_)socket"] {
            set f [slr_foot $s]
            slr_claim $s $f
            lappend atoms [list "socket:[get_property NAME $s]" $f [list $s]]
            incr acc [lindex $f 0]
        }

        # the graphics block, whole: every graphics unit and its cache.
        foreach gx [cells_re "[slr_re_escape $clp]/graphics"] {
            set f [slr_foot $gx]
            slr_claim $gx $f
            lappend atoms [list "graphics:[get_property NAME $gx]" $f [list $gx]]
            incr acc [lindex $f 0]
        }

        # extension core BUNDLED with its private cache (those the atoms above
        # do not already hold).
        foreach {corere cachere} {
            {.*[._]tex_core}    {.*/tcache}
            {.*[._]raster_core} {.*/rcache}
            {.*[._]om_core}     {.*/ocache}
            {.*[._]rtu_core}    {.*/rtcache}
            {.*/dxa_core}       {}
            {.*/geom_core}      {}
        } {
            foreach core [get_cells -quiet -hierarchical -regexp $corere] {
                # Literal prefix match (not a glob -filter: hierarchical names
                # contain [0] which a glob treats as a char class, not literal).
                set cn [get_property NAME $core]
                if {[string first "${clp}/" $cn] != 0 || [slr_is_claimed $cn]} { continue }
                set g [list $core]
                set f [slr_foot $core]
                slr_claim $core $f
                if {$cachere ne ""} {
                    foreach ch [get_cells -quiet -hierarchical -regexp $cachere] {
                        set hn [get_property NAME $ch]
                        if {[string first "${clp}/" $hn] != 0 || [slr_is_claimed $hn]} { continue }
                        set fh [slr_foot $ch]
                        slr_claim $ch $fh
                        lappend g $ch
                        set f [slr_foot_add $f $fh]
                    }
                }
                lappend atoms [list "${cn}+cache" $f $g]
                incr acc [lindex $f 0]
            }
        }

        # cluster-shared caches not bundled above (e.g. an l2 inside the cluster).
        # These count toward this cluster's coverage whether or not the anchor
        # sweep already claimed them.
        foreach ch [get_cells -quiet -hierarchical -regexp {.*/(l2cache)}] {
            set n [get_property NAME $ch]
            if {[string first "${clp}/" $n] != 0} { continue }
            set f [slr_foot $ch]
            incr acc [lindex $f 0]
            if {[info exists anchor_seen($n)]} { continue }
            set anchor_seen($n) 1
            slr_claim $ch $f
            lappend anchor_cells $ch
            set anchor_foot [slr_foot_add $anchor_foot $f]
        }

        # The rest of the cluster (its arbiters, links and switches, and its own
        # cells) joins the anchor beside the L2, so a socket's path to the L2
        # runs between regions and can take the Laguna flops. A child over 1 %
        # of the cluster is left out: it is a unit, and needs an atom.
        current_instance -quiet
        current_instance -quiet $cl
        set rest [get_cells -quiet]
        current_instance -quiet
        foreach c $rest {
            set n [get_property NAME $c]
            if {[slr_is_claimed $n]} { continue }
            if {[get_property IS_PRIMITIVE $c]} {
                set f [list [expr {[get_property PRIMITIVE_SUBGROUP $c] eq "LUT"}] 0 0 0]
            } else {
                set f [slr_foot $c]
                if {[lindex $f 0] > 0.01 * $cl_total} { continue }
            }
            slr_claim $c $f
            lappend anchor_cells $c
            set anchor_foot [slr_foot_add $anchor_foot $f]
            incr acc [lindex $f 0]
            if {![get_property IS_PRIMITIVE $c]} { puts "SLR-PBLOCKS: anchor takes cluster glue $n = [slr_fmt $f]" }
        }

        if {$cl_total > 0} {
            set frac [expr {double($acc)/$cl_total}]
            puts [format "SLR-PBLOCKS: reconcile %s : accounted %d / %d LUT = %.1f%%" $clp $acc $cl_total [expr {100*$frac}]]
            # Reject on either side: <85% means an atom is missing (patterns stale);
            # >115% means cells are double-counted. Both mean the model is unsafe.
            if {$frac < 0.85 || $frac > 1.15} {
                set reconcile_ok 0
                foreach u [slr_unclaimed $cl $cl_total 0.01] {
                    lassign $u n lut
                    lappend unclaimed_report [format "%s : %d LUT (%.1f%%)" $n $lut [expr {100.0*$lut/$cl_total}]]
                }
            }
        }
    }

    # Memory path -> pinned to the memory SLR.
    set mem_cells {}
    set mem_foot {0 0 0 0}
    foreach re {{.*[./]mem_wrsp} {.*[./]mem_data_adapter} {.*[./]bank_adapter}
                {.*[./]mem_(ar_gate|wr_gate|drain)}} {
        foreach c [cells_re $re] {
            if {[slr_is_claimed [get_property NAME $c]]} { continue }
            set f [slr_foot $c]
            slr_claim $c $f
            lappend mem_cells $c
            set mem_foot [slr_foot_add $mem_foot $f]
        }
    }

    set n_compute [llength $atoms]
    puts "SLR-PBLOCKS: $nslr SLRs; $n_compute compute atom(s); LUT ceiling [expr {$ceil*100}]%, hard-block ceiling [expr {$hceil*100}]%"
    puts "SLR-PBLOCKS: anchor shared caches = [slr_fmt $anchor_foot]"
    puts "SLR-PBLOCKS: memory path ([llength $mem_cells] cell(s)) = [slr_fmt $mem_foot]"
    foreach a $atoms { puts "SLR-PBLOCKS: atom [lindex $a 0] = [slr_fmt [lindex $a 1]]" }
    foreach slr $slrs {
        set nm [get_property NAME $slr]
        set c {}
        foreach r $::SLR_RES { lappend c $CAP($nm,$r) }
        puts "SLR-PBLOCKS:   cap $nm = [slr_fmt $c]"
    }

    if {$n_compute == 0 && [llength $anchor_cells] == 0} {
        slr_fail "REJECT — no target instances matched."
        return
    }

    # ---- guardrail 1: atom model must reconcile against the netlist ----
    if {!$reconcile_ok} {
        foreach u $unclaimed_report { puts "SLR-PBLOCKS: unclaimed $u" }
        slr_fail "REJECT — the atom model covers outside 85-115% of a cluster's LUTs; unclaimed blocks over 1%: [expr {[llength $unclaimed_report] ? [join $unclaimed_report {; }] : {none}}]."
    }

    # ---- guardrail 2: a demanded resource with no site inventory means the site
    #      naming is not what this model assumes; its budget would be a no-op. ----
    set total $anchor_foot
    foreach a $atoms { set total [slr_foot_add $total [lindex $a 1]] }
    set ri 0
    foreach r $::SLR_RES {
        if {[lindex $total $ri] > 0} {
            foreach slr $slrs {
                if {$CAP([get_property NAME $slr],$r) == 0} {
                    slr_fail "REJECT — design uses $r but no $r sites found on [get_property NAME $slr]."
                }
            }
        }
        incr ri
    }

    # ---- bin-pack: anchor pinned; atoms packed worst-resource-first, BEST-FIT. ----
    # The anchor holds the shared L2/L3, which every compute atom talks to, so it
    # is pinned to the MIDDLE SLR: the SLR list is the physical adjacency chain
    # (SLR0-SLR1-SLR2), and only the middle is adjacent to every other SLR. An
    # anchor on an end SLR would leave the far SLR two hops from the shared cache
    # — and the end-to-end pair (SLR0<->SLR2) has NO direct SLLs, so that path
    # cannot be Laguna-pipelined at all. The one interface this pushes off-SLR is
    # the anchor's memory port, which crosses a single adjacent boundary.
    array set FILL {}
    foreach slr $slrs {
        foreach r $::SLR_RES { set FILL([get_property NAME $slr],$r) 0 }
    }
    set aidx [expr {$nslr / 2}]
    if {[info exists ::env(SLR_PBLOCKS_ANCHOR)]} {
        set aidx $::env(SLR_PBLOCKS_ANCHOR)
    }
    set anchor_nm [get_property NAME [lindex $slrs $aidx]]
    set ri 0
    foreach r $::SLR_RES {
        incr FILL($anchor_nm,$r) [lindex $anchor_foot $ri]
        incr ri
    }

    # Logic the platform already holds in an SLR's pblock, less any atom under
    # it, is that SLR's before any atom is packed.
    foreach slr $slrs {
        set nm [get_property NAME $slr]
        set pb [get_pblocks -quiet "pblock_dynamic_${nm}"]
        if {$pb eq ""} { continue }
        set pre {0 0 0 0}
        foreach c [get_cells -quiet -of_objects $pb] {
            set n [get_property NAME $c]
            if {[slr_is_claimed $n]} { continue }
            set f [slr_foot $c]
            foreach k [array names ::SLR_CLAIMED] {
                if {[string first "${n}/" $k] == 0} {
                    set neg {}
                    foreach x $::SLR_CLAIMED($k) { lappend neg [expr {-$x}] }
                    set f [slr_foot_add $f $neg]
                }
            }
            set pre [slr_foot_add $pre $f]
        }
        set ri 0
        foreach r $::SLR_RES {
            incr FILL($nm,$r) [lindex $pre $ri]
            incr ri
        }
        puts "SLR-PBLOCKS: platform logic already in $nm = [slr_fmt $pre]"
    }

    set midx 0
    if {[info exists ::env(SLR_PBLOCKS_MEMORY)]} {
        set midx $::env(SLR_PBLOCKS_MEMORY)
    }
    set mem_nm [get_property NAME [lindex $slrs $midx]]
    set ri 0
    foreach r $::SLR_RES {
        incr FILL($mem_nm,$r) [lindex $mem_foot $ri]
        incr ri
    }

    # The anchor and the memory path are pinned, not packed, so nothing else
    # would ever test them: they have to fit their SLRs before any atom is
    # placed beside them.
    set feasible 1
    foreach nm [lsort -unique [list $anchor_nm $mem_nm]] {
        foreach r $::SLR_RES {
            if {$FILL($nm,$r) > int($CEIL($r) * $CAP($nm,$r))} {
                puts "SLR-PBLOCKS: INFEASIBLE — the pinned anchor, memory path and platform logic use $FILL($nm,$r) $r, over the ceiling on $nm ($CAP($nm,$r) $r)."
                set feasible 0
            }
        }
    }

    # Order by the atom's worst resource: the largest fraction of any one
    # resource it would take from the SLR with the least of it. Ordering on LUT
    # alone would defer a DSP-dense atom until the DSP columns are gone.
    set scored {}
    foreach a $atoms {
        lassign $a label foot cells
        set worst 0.0
        set ri 0
        foreach r $::SLR_RES {
            set mincap 0
            foreach slr $slrs {
                set c $CAP([get_property NAME $slr],$r)
                if {$mincap == 0 || $c < $mincap} { set mincap $c }
            }
            if {$mincap > 0} {
                set f [expr {double([lindex $foot $ri]) / $mincap}]
                if {$f > $worst} { set worst $f }
            }
            incr ri
        }
        lappend scored [list $worst $label $foot $cells]
    }
    set order [lsort -real -index 0 -decreasing $scored]

    set assign {}
    foreach a $order {
        if {!$feasible} { break }
        lassign $a worst label foot cells
        # Best-fit: of the SLRs with room under every ceiling, take the one whose
        # WORST resource ends up lowest. First-fit would cram each atom into the
        # first legal SLR and leave the last atoms with nowhere balanced to go —
        # with one SLR's BRAM already spent on the anchor, that packs the design
        # into a corner and fails on the tightest resource (here, DSP).
        set best ""
        set best_peak 2.0
        set sidx 0
        set best_idx -1
        foreach slr $slrs {
            set nm [get_property NAME $slr]
            set fits 1
            set peak 0.0
            set ri 0
            foreach r $::SLR_RES {
                set head [expr {int($CEIL($r) * $CAP($nm,$r)) - $FILL($nm,$r)}]
                if {[lindex $foot $ri] > $head} { set fits 0 ; break }
                if {$CAP($nm,$r) > 0} {
                    set f [expr {double($FILL($nm,$r) + [lindex $foot $ri]) / ($CEIL($r) * $CAP($nm,$r))}]
                    if {$f > $peak} { set peak $f }
                }
                incr ri
            }
            if {$fits && $peak < $best_peak} { set best $nm ; set best_peak $peak ; set best_idx $sidx }
            incr sidx
        }
        if {$best eq ""} {
            puts "SLR-PBLOCKS: INFEASIBLE — atom $label ([slr_fmt $foot]) exceeds ceiling headroom on every SLR."
            set feasible 0
            break
        }
        set ri 0
        foreach r $::SLR_RES {
            incr FILL($best,$r) [lindex $foot $ri]
            incr ri
        }
        lappend assign [list $label $cells $best_idx $foot]
    }

    # ---- report projection ----
    puts "SLR-PBLOCKS: projected per-SLR fill —"
    foreach slr $slrs {
        set nm [get_property NAME $slr]
        set line ""
        foreach r $::SLR_RES {
            set pct [expr {$CAP($nm,$r) > 0 ? 100.0*$FILL($nm,$r)/$CAP($nm,$r) : 0.0}]
            append line [format "  %s %d/%d=%.1f%%" $r $FILL($nm,$r) $CAP($nm,$r) $pct]
            if {$r eq "LUT" && $CAP($nm,$r) > 0} {
                set placed [expr {$FILL($nm,$r) / $::SLR_PREOPT_LUT_RATIO}]
                append line [format " (pre-opt; placed ~%d=%.1f%% at 1/%.2f)" [expr {int($placed)}] \
                    [expr {100.0 * $placed / $CAP($nm,$r)}] $::SLR_PREOPT_LUT_RATIO]
            }
        }
        puts "SLR-PBLOCKS:   $nm :$line"
    }

    # ---- guardrail 3: feasibility ----
    if {!$feasible} {
        slr_fail "INFEASIBLE — no ceiling-legal assignment exists (design too dense to floorplan safely)."
    }

    # ---- apply ----
    set regions {}
    if {[llength $anchor_cells]} {
        set pb [slr_pblock_of [lindex $slrs $aidx]]
        add_cells_to_pblock $pb $anchor_cells
        puts "SLR-PBLOCKS: anchor -> $anchor_nm ([get_property NAME $pb]) <- [llength $anchor_cells] shared cache/control cell(s)"
        lappend regions [list anchor $aidx $anchor_cells]
    }
    if {[llength $mem_cells]} {
        set pb [slr_pblock_of [lindex $slrs $midx]]
        add_cells_to_pblock $pb $mem_cells
        puts "SLR-PBLOCKS: memory path -> $mem_nm ([get_property NAME $pb]) <- [llength $mem_cells] cell(s)"
        lappend regions [list memory $midx $mem_cells]
    }
    foreach as $assign {
        lassign $as label cells sidx foot
        set pb [slr_pblock_of [lindex $slrs $sidx]]
        add_cells_to_pblock $pb $cells
        puts "SLR-PBLOCKS: $label -> [get_property NAME [lindex $slrs $sidx]] ([get_property NAME $pb]) : [slr_fmt $foot]"
        lappend regions [list $label $sidx $cells]
    }
    puts "SLR-PBLOCKS: applied [llength $regions] region(s)."

    # ---- SLR crossings: Laguna registers, SLL budget, V-IF-2 gaps ----
    slr_crossings $slrs $regions
}

slr_pblocks_run
