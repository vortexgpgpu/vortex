// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// RAMB18E2 against the UNISIM model, one instance pair per configuration.
// The reference runs with SIM_COLLISION_CHECK="NONE": with collision checks on,
// UNISIM drives X on same-edge read/write collisions, which the model resolves
// as read-old-data. Same-edge writes from both ports to one word are undefined
// in hardware and are not generated.

`timescale 1ns/1ps
`define VX_INITS \
  .INIT_00(256'hd5ebd71b56d8b6deee1f27bb55b316280ebfb0dd1af5bb92b2e33b0594b89bc9), \
  .INIT_01(256'h74d11743731b71573b4259bd5508b580c0eae3e44f949eccc089828a312948c8), \
  .INIT_02(256'h0eb1273106376a83f1bdfb7739db6d4d115e538f3f371400d5c938a5bf6ed897), \
  .INIT_03(256'h465035594885898547e999f05d4004424e2f6975c55d051ee36ea11ff329f403), \
  .INIT_04(256'heb810624a157eaecfedee4d064bbc7a55ce2a29663e878b699f42b66ebaf152e), \
  .INIT_05(256'h8d211406dc0ea17175e8cd7009004835c97350f532aa8b80ff3a179d46a9ff64), \
  .INIT_06(256'ha8160a561b47ccbed9b281c6609f3d49b462bd3ebba9ef74fa3b4c23bdc64661), \
  .INIT_07(256'he8c3a5842016fad4a16f2713363f623cc5f4994afe62ab3339fe97d36fee852d), \
  .INIT_08(256'he3afd0b6b02bca30b9722e50250ce662ae72fd8be48dbb167369096ff7d36ab7), \
  .INIT_09(256'h38046437b130e3cacf964b0dd64cf6c50b035498fff857e3bbdf3d45fdd9ff4e), \
  .INIT_0A(256'hce5f3c2017d52e3b67ac7d5e8b251f139416ea7fff402c937f285ccb1edbfef4), \
  .INIT_0B(256'h9b8c2a4f450acab2ff714a176a95f8da628a2b36bdb574f154ae7fa9401b8990), \
  .INIT_0C(256'h957446e608f8eaf42ba93e37e3a072ae2d65c1da96fdce4847b3b80f51c87d7d), \
  .INIT_0D(256'haa6ecbf42716aea4fe64c5918363dae9620863944a19d3f26a63f091b3df9c9c), \
  .INIT_0E(256'hd89534b6cb292c6cf6d87cf2bbdd1b5eb1fa8066e6496d30bb404eff7c0e8562), \
  .INIT_0F(256'he338bb4b036661765df6222b692eb48f2e88092e5ad267e5e5188abb94983546), \
  .INIT_10(256'h4a13fb3fa17a6a09925f3162200e999e14de734f0535f9c4c9b809463c533460), \
  .INIT_11(256'hc59f69eb0be04b56956e3b6fa4352dfbefe41a3326753491a7a8087f14b0b856), \
  .INIT_12(256'h4fff30f75fa1c09ac13e20fa8a305646f72691af0a804170bd9fbd2e084957f9), \
  .INIT_13(256'hafea5b87ff6b78da029e51d8bc96791f5c4dcc8b969abb51ade60a192816acd8), \
  .INIT_14(256'hd7ddf9832a04ecc0721099f8437bc2b0a81ab6b4846b2ec4e9c4b704012589ee), \
  .INIT_15(256'hb7ac5d429bd62d9f77f007c39d5c6d3ebc3ed0dc1234be4590d5a688e758297e), \
  .INIT_16(256'h8cfe452aab7f084e167f91710f7914edbade2964eebf2a277ced64f22a936111), \
  .INIT_17(256'h7a87dca1e6db05a66722f9904356b7c35040d156f3bff7db5227bf5af44d1fba), \
  .INIT_18(256'hf0989101a5b2c0a3ac8d6a30314adff02321722b342a7306a3845c5d2cfd75ee), \
  .INIT_19(256'h127dbf9ad085b6fc2245664e62ca6afc9f3777ceae50c4426ee365a172035b0f), \
  .INIT_1A(256'h1992f3763a135ff5764779730327087b7dbde6fbb1cffefc8645e62784f46c27), \
  .INIT_1B(256'he9d6315a48860e547cc81144a7d4efe90b28dcf730932811f95099ce47c5ce32), \
  .INIT_1C(256'hce26b6b8c316f212f7cf027f1e15b5174047a69e58b152992584e5c5e319cafc), \
  .INIT_1D(256'h53412c15ab461486bbd99747d3f69c8b123eb38de786f3c20686cd5a9736dc25), \
  .INIT_1E(256'h6e771a0d55a94ada816891a7b570cf2c27433f776a9cf6c25415bfd322682d55), \
  .INIT_1F(256'h6328de63716eefddf112f088e22312b47bd061d4956452bdff77811f8018aab8), \
  .INIT_20(256'h63e89704d9334a8e8b072dfaf3f6980d58bbcf64961e35b4c82b726c47cfbbfc), \
  .INIT_21(256'h6871778d352c0c7f4cde3a833e2512c607f04b4ab409af9ce1a0604522fdea16), \
  .INIT_22(256'h4c90957547abe263553bec0db3b789f465a2b9a47313aa1679439359f078fa0f), \
  .INIT_23(256'h1b9f326bfc14fc78affdabcce27bd57679aff8408aaa135ba16632cc73ec16d2), \
  .INIT_24(256'h4869692a8d00da5a635260f26f1a1d4c7cf0a7effb4a0082090c45ab7527562c), \
  .INIT_25(256'hf7d53f396329976cc7980d910fcba03d7e60bcc4af7f145713039a62df75ce2b), \
  .INIT_26(256'h75c02bda614f5430364d61c9c6a6fcb912821f06d898694dc1aed07cd370e9a3), \
  .INIT_27(256'h8de0314c1f9134154c6934fcea900780406a5725127ae123091997f7ccc4912f), \
  .INIT_28(256'h9ae633b4a0d3990a476752a9e70ff2a02190a18c71825befdf0c1966960651bf), \
  .INIT_29(256'hc531020bff1fabf66dc99b1bdb859d65c26d5e7b6e1519c15217d35c92c6981f), \
  .INIT_2A(256'he44e06e5df88466d621c30c46503f04cea8fa689acd4f858548c4489d1bbf6ce), \
  .INIT_2B(256'h397ed36957c9e0e5630c0b030742889eacfeb5f170f2b98e61b9e457c0baca53), \
  .INIT_2C(256'h59d95de0bb257ec1cf3c73c679ac9ea5d5fe7f676e6523435ecf6a05d3308266), \
  .INIT_2D(256'he8f1f4da9b5af2a03f1ed46e0b6d33dc744d1e565d2ebea55b1ce95d40a34809), \
  .INIT_2E(256'h51baed40a6d72d3adc521dafbb3b39668b1ca163bea753b1f3e5a58a82b4acb1), \
  .INIT_2F(256'hfa2524fe429808e4b4b999b28bb0822217298392a1acb56c7a69889eb4313031), \
  .INIT_30(256'h4f4f40c474e180d4fff41308daabd5c725b72a9728e42ac01e5ab6de57d4c928), \
  .INIT_31(256'he776662d7a8dd0321ba635f660547f99ad65ca6cf50410fb2e678a734f738221), \
  .INIT_32(256'hf13a1b46f66008297eec1e4b34b1e860ac91156feb6a28ae1b0720e1409878b6), \
  .INIT_33(256'habee20b3925e3fee9a0b8125c374ca8ceb8aa278d84af9deb201a1b265c1524b), \
  .INIT_34(256'h9ebb55b610555b7abbac86a6667f2114b7e54a4bfdf7e4048e4fac39abba3c20), \
  .INIT_35(256'h4660b8151424be752403daa7167131e0b12b1ec97901668e997cef546c3c137f), \
  .INIT_36(256'h1e48d1c4d50c1e3d1a19526ec07d00d1faf4b7239eef4b938f50bf0d0fc0cc8d), \
  .INIT_37(256'hf25a35e4d25e97d83570a98267013e5ffacb519e565d44eabec5f4fa6c2c4c01), \
  .INIT_38(256'hbc311b8c6ea39612559827983a6fd133be2aef5ae815dbdcea4f5c224b3f41eb), \
  .INIT_39(256'hf7783456d7b94f43f538cc43087a3c3aede1af7df0f4de99efc3e542db3edd2b), \
  .INIT_3A(256'h714593ea096c939a2de3b71831b5398bc95d435e75b3033b37e3d55c618ed306), \
  .INIT_3B(256'h2e3ef323f4b667463035a46183487ed74cc99146743ae80284ba8933b4843681), \
  .INIT_3C(256'h532c2a158ba29a2abfbf8626fe209ebc50587ddbdeb76202fe05e7e49ee60def), \
  .INIT_3D(256'h657478685b74f0fcabc014bf873f2d36fcae7edf9d738314e87287c71fc0d9ad), \
  .INIT_3E(256'ha249f355a6c912bcb60ebdf83e12e0033c3d6ba725c03fa8f7a77f4f19b6a93d), \
  .INIT_3F(256'he253c869f1102970ab26ac4b06b1dd9355cb13ee6c2aed10c6a2b54c6e79eab5), \
  .INITP_00(256'hd710571a9a45206008186d514bceec399cd0671c9d1095270e35c9dc050f693e), \
  .INITP_01(256'hde014e2656017616de856000c39ed707fd5ac163fbae995a0988307ec1c7ec71), \
  .INITP_02(256'h7090cf1e6e4329625a1b1f6f75322aa0795b9673fc9809643c735270b0db60eb), \
  .INITP_03(256'hdfe111c4837e199e12ab5193a7843499348c151d51048be430967df4471ec766), \
  .INITP_04(256'h4b84312e1b7c4119b23296651d08f5c8e3cf3fd07ed4f46213f7b05e61bafec6), \
  .INITP_05(256'ha0b575a1c78dd0909f51bacfea4034d531087957810e0c9a7bbc0ca93cd2dae1), \
  .INITP_06(256'h07e01fbd14119823ebc0e2f65213e91f612b9f305e675f73ae412ea07816f229), \
  .INITP_07(256'h83ba33468192d0a43a198fc39319a8f9c4e77115e978a6e6fa90e6e11c63bc48)

module pair #(
  parameter [63:0] SEED = 64'h1,
  parameter integer RWA = 36, parameter integer RWB = 36,
  parameter integer WWA = 36, parameter integer WWB = 36,
  parameter WMA = "READ_FIRST", parameter WMB = "READ_FIRST",
  parameter integer DOA = 1, parameter integer DOB = 1,
  parameter RPA = "RSTREG", parameter RPB = "RSTREG",
  // {RSTREGB, RSTREGARSTREG, RSTRAMB, RSTRAMARSTRAM, ENBWREN, ENARDEN, CLKBWRCLK, CLKARDCLK} inverted
  parameter [7:0] INV = 8'h00,
  parameter integer SPLIT = 0,
  parameter [17:0] IA = 0, parameter [17:0] IB = 0,
  parameter [17:0] SA = 0, parameter [17:0] SB = 0
) (input clk, input clk2);
  reg [63:0] state = SEED;
  function automatic [63:0] rnd();
    state = state ^ (state << 13);
    state = state ^ (state >> 7);
    state = state ^ (state << 17);
    return state;
  endfunction

  localparam integer MAXW = 36;
  localparam SDP_RD = (RWA == MAXW);
  localparam SDP = SDP_RD || (WWB == MAXW);
  localparam SAME_EDGE = (SPLIT == 0) && (INV[0] == INV[1]);
  localparam integer DBA = (RWA == 0) ? 1 : (RWA < 9) ? RWA : RWA / 9 * 8;
  localparam integer DBB = (RWB == 0) ? 1 : (RWB < 9) ? RWB : RWB / 9 * 8;
  localparam [15:0] MDA = SDP_RD ? '1 : ({16{1'b1}} >> (16 - DBA));
  localparam [15:0] MDB = SDP_RD ? '1 : ({16{1'b1}} >> (16 - DBB));
  localparam [1:0] MPA = SDP_RD ? '1 : (RWA >= 9) ? ({2{1'b1}} >> (2 - DBA / 8)) : '0;
  localparam [1:0] MPB = SDP_RD ? '1 : (RWB >= 9) ? ({2{1'b1}} >> (2 - DBB / 8)) : '0;

  integer cycles, mismatches = 0;
  wire clkb = SPLIT ? clk2 : clk;
  reg [13:0] addra, addrb;
  reg [15:0] dina, dinb;
  reg [1:0] dinpa, dinpb, wea;
  reg [3:0] webwe;
  reg ena, enb, rstrama, rstramb, rstrega, rstregb, regcea, regceb;
  wire [15:0] doutadout_ref, doutadout_dut;
  wire [15:0] doutbdout_ref, doutbdout_dut;
  wire [1:0] doutpadoutp_ref, doutpadoutp_dut;
  wire [1:0] doutpbdoutp_ref, doutpbdoutp_dut;
  wire [15:0] casdouta_ref, casdouta_dut;
  wire [15:0] casdoutb_ref, casdoutb_dut;
  wire [1:0] casdoutpa_ref, casdoutpa_dut;
  wire [1:0] casdoutpb_ref, casdoutpb_dut;
  RAMB18E2 #(`VX_INITS,
    .READ_WIDTH_A(RWA), .READ_WIDTH_B(RWB), .WRITE_WIDTH_A(WWA), .WRITE_WIDTH_B(WWB),
    .WRITE_MODE_A(WMA), .WRITE_MODE_B(WMB), .DOA_REG(DOA), .DOB_REG(DOB),
    .RSTREG_PRIORITY_A(RPA), .RSTREG_PRIORITY_B(RPB), .INIT_A(IA), .INIT_B(IB), .SRVAL_A(SA), .SRVAL_B(SB),
    .IS_CLKARDCLK_INVERTED(INV[0]), .IS_CLKBWRCLK_INVERTED(INV[1]), .IS_ENARDEN_INVERTED(INV[2]),
    .IS_ENBWREN_INVERTED(INV[3]), .IS_RSTRAMARSTRAM_INVERTED(INV[4]), .IS_RSTRAMB_INVERTED(INV[5]),
    .IS_RSTREGARSTREG_INVERTED(INV[6]), .IS_RSTREGB_INVERTED(INV[7]), .SIM_COLLISION_CHECK("NONE")
  ) u_ref (
    .DOUTADOUT(doutadout_ref), .DOUTBDOUT(doutbdout_ref), .DOUTPADOUTP(doutpadoutp_ref), .DOUTPBDOUTP(doutpbdoutp_ref),
    .CASDOUTA(casdouta_ref), .CASDOUTB(casdoutb_ref), .CASDOUTPA(casdoutpa_ref), .CASDOUTPB(casdoutpb_ref),
    .ADDRARDADDR(addra), .ADDRBWRADDR(addrb), .ADDRENA(1'b1), .ADDRENB(1'b1),
    .CASDIMUXA(1'b0), .CASDIMUXB(1'b0), .CASDINA('0), .CASDINB('0),
    .CASDINPA('0), .CASDINPB('0), .CASDOMUXA(1'b0), .CASDOMUXB(1'b0),
    .CASDOMUXEN_A(1'b1), .CASDOMUXEN_B(1'b1), .CASOREGIMUXA(1'b0), .CASOREGIMUXB(1'b0),
    .CASOREGIMUXEN_A(1'b1), .CASOREGIMUXEN_B(1'b1), .CLKARDCLK(clk), .CLKBWRCLK(clkb),
    .DINADIN(dina), .DINBDIN(dinb), .DINPADINP(dinpa), .DINPBDINP(dinpb),
    .ENARDEN(ena), .ENBWREN(enb), .REGCEAREGCE(regcea), .REGCEB(regceb),
    .RSTRAMARSTRAM(rstrama), .RSTRAMB(rstramb), .RSTREGARSTREG(rstrega), .RSTREGB(rstregb),
    .SLEEP(1'b0), .WEA(wea), .WEBWE(webwe));
  VXM_RAMB18E2 #(`VX_INITS,
    .READ_WIDTH_A(RWA), .READ_WIDTH_B(RWB), .WRITE_WIDTH_A(WWA), .WRITE_WIDTH_B(WWB),
    .WRITE_MODE_A(WMA), .WRITE_MODE_B(WMB), .DOA_REG(DOA), .DOB_REG(DOB),
    .RSTREG_PRIORITY_A(RPA), .RSTREG_PRIORITY_B(RPB), .INIT_A(IA), .INIT_B(IB), .SRVAL_A(SA), .SRVAL_B(SB),
    .IS_CLKARDCLK_INVERTED(INV[0]), .IS_CLKBWRCLK_INVERTED(INV[1]), .IS_ENARDEN_INVERTED(INV[2]),
    .IS_ENBWREN_INVERTED(INV[3]), .IS_RSTRAMARSTRAM_INVERTED(INV[4]), .IS_RSTRAMB_INVERTED(INV[5]),
    .IS_RSTREGARSTREG_INVERTED(INV[6]), .IS_RSTREGB_INVERTED(INV[7]), .SIM_COLLISION_CHECK("ALL")
  ) u_dut (
    .DOUTADOUT(doutadout_dut), .DOUTBDOUT(doutbdout_dut), .DOUTPADOUTP(doutpadoutp_dut), .DOUTPBDOUTP(doutpbdoutp_dut),
    .CASDOUTA(casdouta_dut), .CASDOUTB(casdoutb_dut), .CASDOUTPA(casdoutpa_dut), .CASDOUTPB(casdoutpb_dut),
    .ADDRARDADDR(addra), .ADDRBWRADDR(addrb), .ADDRENA(1'b1), .ADDRENB(1'b1),
    .CASDIMUXA(1'b0), .CASDIMUXB(1'b0), .CASDINA('0), .CASDINB('0),
    .CASDINPA('0), .CASDINPB('0), .CASDOMUXA(1'b0), .CASDOMUXB(1'b0),
    .CASDOMUXEN_A(1'b1), .CASDOMUXEN_B(1'b1), .CASOREGIMUXA(1'b0), .CASOREGIMUXB(1'b0),
    .CASOREGIMUXEN_A(1'b1), .CASOREGIMUXEN_B(1'b1), .CLKARDCLK(clk), .CLKBWRCLK(clkb),
    .DINADIN(dina), .DINBDIN(dinb), .DINPADINP(dinpa), .DINPBDINP(dinpb),
    .ENARDEN(ena), .ENBWREN(enb), .REGCEAREGCE(regcea), .REGCEB(regceb),
    .RSTRAMARSTRAM(rstrama), .RSTRAMB(rstramb), .RSTREGARSTREG(rstrega), .RSTREGB(rstregb),
    .SLEEP(1'b0), .WEA(wea), .WEBWE(webwe));
  wire [71:0] got_ref = {doutbdout_ref & MDB, doutadout_ref & MDA, doutpbdoutp_ref & MPB, doutpadoutp_ref & MPA,
                casdouta_ref, casdoutb_ref, casdoutpa_ref, casdoutpb_ref};
  wire [$bits(got_ref)-1:0] got_dut = {doutbdout_dut & MDB, doutadout_dut & MDA, doutpbdoutp_dut & MPB, doutpadoutp_dut & MPA,
                casdouta_dut, casdoutb_dut, casdoutpa_dut, casdoutpb_dut};

  task automatic check();
    if (got_ref !== got_dut) begin
      mismatches = mismatches + 1;
      if (mismatches <= 5)
        $display("mismatch %m @%0t: ref=%h model=%h", $time, got_ref, got_dut);
    end
  endtask

  task automatic drive();
    reg [63:0] r;
    reg wr_a, wr_b;
    r = rnd();
    addra = r[13:0];
    r = rnd();
    if (r[1:0] != 0) addra = addra & 14'h21ff;
    r = rnd();
    addrb = r[13:0];
    r = rnd();
    if (r[1:0] != 0) addrb = addrb & 14'h21ff;
    r = rnd();
    {dinpa, dina} = r[17:0];
    r = rnd();
    {dinpb, dinb} = r[17:0];
    r = rnd();
    wea = r[1:0] & {2{r[60]}};
    webwe = r[11:8] & {4{r[61]}};
    r = rnd();
    ena = (r[1:0] != 0) ^ INV[2];
    enb = (r[3:2] != 0) ^ INV[3];
    rstrama = (r[7:4] == 0) ^ INV[4];
    rstramb = (r[11:8] == 0) ^ INV[5];
    rstrega = (r[15:12] == 0) ^ INV[6];
    rstregb = (r[19:16] == 0) ^ INV[7];
    regcea = (r[21:20] != 0);
    regceb = (r[23:22] != 0);
    wr_a = !SDP && (ena ^ INV[2]) && (|wea);
    wr_b = (enb ^ INV[3]) && (SDP ? (|webwe) : (|webwe[1:0]));
    if (SAME_EDGE && wr_a && wr_b) addrb[13] = ~addra[13];
  endtask

  initial begin
    if (!$value$plusargs("CYCLES=%d", cycles)) cycles = 200000;
    drive();
    #200;
    for (integer n = 0; n < cycles; n = n + 1) begin
      drive();
      #1 check();
      #4 check();
      #4 check();
      #1;
    end
  end
endmodule

module tb;
  reg clk = 1'b0, clk2 = 1'b0;
  integer cycles;
  // 36-bit SDP, READ_FIRST, output register, one clock
  pair #(.SEED(64'hd01bb526d033848d), .IA(18'h351c7), .IB(18'h56da), .SA(18'h22a7f), .SB(18'h21a94),
    .RWA(36), .RWB(0), .WWA(0), .WWB(36), .WMA("READ_FIRST"), .WMB("READ_FIRST"), .DOA(1), .DOB(1)) p0 (clk,
    clk2);
  // 36-bit SDP, NO_CHANGE, no output register, two clocks
  pair #(.SEED(64'ha5f3241680bb05d9), .IA(18'ha77b), .IB(18'h7b4c), .SA(18'h69ba), .SB(18'h168f4), .RWA(36),
    .RWB(0), .WWA(0), .WWB(36), .WMA("NO_CHANGE"), .WMB("NO_CHANGE"), .DOA(0), .DOB(0), .SPLIT(1)) p1 (clk,
    clk2);
  // 36-bit SDP, WRITE_FIRST, REGCE priority, every pin inverted
  pair #(.SEED(64'h3bea4d9237475e47), .IA(18'h34515), .IB(18'h27adf), .SA(18'h1adc6), .SB(18'h3ff53),
    .RWA(36), .RWB(0), .WWA(0), .WWB(36), .WMA("WRITE_FIRST"), .WMB("WRITE_FIRST"), .DOA(1), .DOB(1),
    .RPA("REGCE"), .RPB("REGCE"), .INV(8'hff)) p2 (clk, clk2);
  // 36-bit read / 18-bit write
  pair #(.SEED(64'h239b6ebeedddeb4d), .IA(18'h1ae76), .IB(18'h343d0), .SA(18'h1138c), .SB(18'h1ec1e),
    .RWA(36), .RWB(0), .WWA(0), .WWB(18), .WMA("READ_FIRST"), .WMB("READ_FIRST"), .DOA(0), .DOB(0)) p3 (clk,
    clk2);

  initial begin
    if (!$value$plusargs("CYCLES=%d", cycles)) cycles = 200000;
    #200;
    for (integer n = 0; n < cycles; n = n + 1) begin
      #2 clk = 1'b1;
      #2 clk2 = 1'b1;
      #3 clk = 1'b0;
      #1 clk2 = 1'b0;
      #2;
    end
    #1;
    $display("EQUIV ramb18e2_sdp cycles=%0d mismatches=%0d", cycles, p0.mismatches + p1.mismatches + p2.mismatches + p3.mismatches);
    $finish;
  end
endmodule
