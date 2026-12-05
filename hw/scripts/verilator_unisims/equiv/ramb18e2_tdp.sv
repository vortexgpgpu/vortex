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
  .INIT_00(256'he53098a3593fed8f51d5d86aebe306803bc22c653bc36b945a7f41e073ba96af), \
  .INIT_01(256'h81be59c6a0e13dc1082c4a9e445bc065b64e77ddc8dbd36a13cb95e148b85b79), \
  .INIT_02(256'h5e1b4b243698b8f017ff4d5117e6311a468252d1ef27da22b16a1f117690baf8), \
  .INIT_03(256'h27fc8b5619191d73a8e55559b1698b26bae74b650758e6dafc69af5dc262e700), \
  .INIT_04(256'h88f6a694399a6ea68c7edbf428e9f5dcbaae2510b9de7136eb163cef92089e89), \
  .INIT_05(256'h84624d4f3c1567fea11f4bf3c23c61410513480fcd985befd4815e0da983e2cc), \
  .INIT_06(256'he14c545ea53552215254be1d884494f580e2a793212e9bd3acac45ae75233b14), \
  .INIT_07(256'h367cec79c5276bb47e5988416135383f5a67dc702a413fb880574e52adbad678), \
  .INIT_08(256'h274828ae7dbca4376291d8bfdd4cb4be0183447b7a62a6f634531a4eeb7f0a41), \
  .INIT_09(256'h30f3fc344083e04e5f8e13065e7c5d30787ba9639a28e5347a8e39126fabf461), \
  .INIT_0A(256'h2452b68c6c3a7564151b8109b279ed7e650b26d4bbac90b63fd03599e73384a3), \
  .INIT_0B(256'he110b4b007152bac1769d60d3ca9df36f33a2ec73359532c766abffc7487af54), \
  .INIT_0C(256'ha8d9339aba3a1fcd52dbc979058222713d148641e13a16eb71979d14f1160cfc), \
  .INIT_0D(256'h0ea0d639dc58fb370de7e8380a3b87a703dff9c38ba4bd6c3f8116f893e39ed2), \
  .INIT_0E(256'h0367dae78238a226ccd814d013ad20e19426fdb8b428b43f8fb0aee947909024), \
  .INIT_0F(256'hf84c850a5208fed8ba2e113421efcaa2d07bfb1142b6693a34cb6144bcf25c54), \
  .INIT_10(256'h67f414485fb6b489c0900620dc0e80561a79a041651dbc9d7d11087196e692a1), \
  .INIT_11(256'hff083ae2f1a24b9cd7fc75169f7cfbedd5c827e3aa1e2d66b418507aa046cd06), \
  .INIT_12(256'h2d4f339a408a33200eb0f83fc364747b61dac153e4eb3ab3b774b00b064f5460), \
  .INIT_13(256'h3794a09d8a2f41b048fe8bd39a50cfd62e16574fa39cf4834081a076d1005d8d), \
  .INIT_14(256'h13c8351707096b79e0614564030fa480684ca3b4a531221d3702ad466a5ae837), \
  .INIT_15(256'he798df36a61e46ebef90d4933758c93680c866284f9ab01cc0dc246bfee97a20), \
  .INIT_16(256'hf8de2b934b94fe9410d600be59887dec0749f7b3871f3183ab380b671653f0e0), \
  .INIT_17(256'hd29450fcde7ec6ddef2e8fd297d6e6a394b3fb651d5ac68b0094870652fccca8), \
  .INIT_18(256'hb7209d340a13d6975dd34082edb201a38afdfbf718cc171245eb529facf8b228), \
  .INIT_19(256'h12b889ea5dd15d172fcd2eb433ebe74b7fe5f4183b2b3d8d40b54299ecc72b5a), \
  .INIT_1A(256'h161e8fc9c0448ad9a8110ce4f798d314b6384e35c62e02211c0f276b90778edb), \
  .INIT_1B(256'h8a0d09f51421cb510128e625bbae99930ce373e038f8b62032b9500c9387debe), \
  .INIT_1C(256'h086e97ba006cbf25319150ca80a9abf23a6288b88ce8cfe946c8fbd37ec83b96), \
  .INIT_1D(256'h5e8044b069b8f2f64367b9408dacee754d35ea0720411c1f6d1f0c8d2777e659), \
  .INIT_1E(256'he22c938e1573fbfea4079ee2b78ec50696ac71682579ecfc01635215a4833979), \
  .INIT_1F(256'h561d51af405df70e9e1ec97dc28d0f4527d070eca2c472389539a03a89c81253), \
  .INIT_20(256'he582c11071c334049bbdf8029036012a5897f51df9c3f05f0618b1105e25407d), \
  .INIT_21(256'h385595463fda683f14256079734eee90f7e4e2bd86572a0dac6c20d02e9ec6a5), \
  .INIT_22(256'h95efbad5c60e95e66daad6e460482a5e7b7ba297c81e54fd8554959a9208ada1), \
  .INIT_23(256'h14b870e5371fefe3a68e532730dd25f1473c3cc96488873e2b3f787943477652), \
  .INIT_24(256'hb869340c4800978c0c5d57994f9dd1f2445e7ed6fab332b084540688b999648f), \
  .INIT_25(256'h36bdabb608a159ed1b9db11f797109cc78eac00312956218afac7b34e42f23dd), \
  .INIT_26(256'hac80a80e8ab6a2e5976f69a8a69e6d3b7f8af92ac0b627e6f473d3c69990429b), \
  .INIT_27(256'hbb40a1f13916b4269c8ac6c856b068f433b0685ab53f6ad0082e51ec6bdc513b), \
  .INIT_28(256'h2b3c7d517c389ecc82ee9cd2ec16fe70453278021a44e5c12f7eeda5117b6b1b), \
  .INIT_29(256'h74c2d0dd0c712a65f15bf0b0e3ffc20a15a7ecbbc5194d0943450e15baefbd6e), \
  .INIT_2A(256'hcf5c09774e24b2cd40871b236ab933588c5a828fdeb407da39952f854e23fcab), \
  .INIT_2B(256'h08c02b62eb9a9fe27f5ae4d924af26fce9324d67482b15572dad2ea435142036), \
  .INIT_2C(256'hc9ba75ff3874bd7b0daaaf35e724e153bfceb18d894381b61d6572013dd2c7c2), \
  .INIT_2D(256'he2bee3b21db1f0ca659579f75feeb43dd61335aa24b0a197182093fb90c20c81), \
  .INIT_2E(256'h509f0680414642873feed9b4083d7c6718b65933aac8f417a51ef757006aae1f), \
  .INIT_2F(256'h5531bf121957a4d67d1750fe7daf7ff974ece81a42aeb59780d8eab0299ab334), \
  .INIT_30(256'h851a786942969d476c75a1107cf64239e0c7511eab6282d5ab2f4be67675979a), \
  .INIT_31(256'h69bf6e1fbeb4584e86a2a6f10e40fb185e6d2d062963b7a96feecffa4cdcb7cc), \
  .INIT_32(256'h0f0c2b4b493c390b01625375a78f752ca9215185f72bd5758131ace38012e022), \
  .INIT_33(256'hcf5ee5a8ed6de41078f28f18dd807c678cf5ceaaf75b21113a64555e72642000), \
  .INIT_34(256'h97dd5f71c12be72abb15f2006de54d357143dfbe587ff2b220a792a26d3ef076), \
  .INIT_35(256'hb8b24942fe18cc6f6d1cdc9956276554dc305f675c770f2a07fae2f118d642da), \
  .INIT_36(256'h632dea9cc6c3691f846537439f211028180da6f723288f402d6012f4e672caf6), \
  .INIT_37(256'h32b478dea54034229e08c294aa2d042a28765da12c08e66bd7ebae64a3a74d4f), \
  .INIT_38(256'h5849ad73a71fb7b1e82877eb66001401a1a7afbddecec5c11a7ed7dbd7553ca5), \
  .INIT_39(256'hecc89e34b706ca42d4d09ee4a1725f50e37843a7bff0924011e273beb27969da), \
  .INIT_3A(256'h6e6112055023ed00b2ed29f435e510c1f72fc42014c747f52b9797701442b59c), \
  .INIT_3B(256'h3a72c40e6c10c13520211576b68707a9ee3dddd0ac0739ffdb0170b25ce4d73d), \
  .INIT_3C(256'h48493246b7977064c31ed64520367996e3500fdf8fbba0aabc99064cb1b51235), \
  .INIT_3D(256'hf147cdbb92cd6ab8653f3b8a2a05fdd262a2771a42548112eeef10c0ad1b1772), \
  .INIT_3E(256'h8474690d1a73e032d968210d5f24b57e920dace0acb1cff3c913d9ac0cd78e2f), \
  .INIT_3F(256'hcec953101b57231094b6d460f8308a1ef58e845231cd9253baa24b558f642499), \
  .INITP_00(256'hbe6d970b47dfa7e0aa2e25c17752883f3fce617866b79317c205edeb81ac1161), \
  .INITP_01(256'h2991e94f17ee34a0a3873b8209579720bf0a6dbabb8310cc7864c7fe5c02a9d4), \
  .INITP_02(256'hf1041245d809f8b9e73364cf0c7599f341f02732a6a56ceaa6bdc29ad0fbffdb), \
  .INITP_03(256'hb167db77d996793fc0dac5cbb477b5860c37bd2158043184fdfb3a3ab08d7c7e), \
  .INITP_04(256'hcc6a9167d974efb3a40ce9082517e062de675d482c35368274964dc505fb7a67), \
  .INITP_05(256'hdb7a9867ed4a7f180e135152e8a87721f7a60ec2487728bbd7756131ab38a3f7), \
  .INITP_06(256'h75e1e6ac316038289b1989268fa809d581a3f3a7e3dc80d9e975a7012ae5c625), \
  .INITP_07(256'hba0d0b9996e988619b26cbefddfd290f864e63f52d161931ffb9868c408fb43c)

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
  // 18/18 TDP, WRITE_FIRST, no output registers, one clock
  pair #(.SEED(64'hb3464a04ad517c3b), .IA(18'h35b13), .IB(18'h1ad96), .SA(18'h20964), .SB(18'h32bc7),
    .RWA(18), .RWB(18), .WWA(18), .WWB(18), .WMA("WRITE_FIRST"), .WMB("WRITE_FIRST"), .DOA(0), .DOB(0)) p0
    (clk, clk2);
  // 18/18 TDP, READ_FIRST, output registers, REGCE priority, inverted pins
  pair #(.SEED(64'hbd27244607eb8d4d), .IA(18'h2569d), .IB(18'h1dab2), .SA(18'h20463), .SB(18'h1ff55),
    .RWA(18), .RWB(18), .WWA(18), .WWB(18), .WMA("READ_FIRST"), .WMB("READ_FIRST"), .DOA(1), .DOB(1),
    .RPA("REGCE"), .RPB("REGCE"), .INV(8'hfc)) p1 (clk, clk2);
  // 9/9 TDP, NO_CHANGE, two clocks
  pair #(.SEED(64'h4e15e826f5748ebf), .IA(18'h3573c), .IB(18'h34e9f), .SA(18'h8591), .SB(18'h2504b),
    .RWA(9), .RWB(9), .WWA(9), .WWB(9), .WMA("NO_CHANGE"), .WMB("NO_CHANGE"), .DOA(1), .DOB(0), .SPLIT(1))
    p2 (clk, clk2);
  // 18/9 TDP, READ_FIRST / WRITE_FIRST
  pair #(.SEED(64'h5ec9deb32a104ec5), .IA(18'h3aa17), .IB(18'h342d2), .SA(18'h22e06), .SB(18'h18ee9),
    .RWA(18), .RWB(9), .WWA(18), .WWB(9), .WMA("READ_FIRST"), .WMB("WRITE_FIRST"), .DOA(0), .DOB(1)) p3
    (clk, clk2);
  // 4/2 TDP, WRITE_FIRST / NO_CHANGE, two clocks
  pair #(.SEED(64'h63bab16ed2e279e5), .IA(18'h3200f), .IB(18'h1b616), .SA(18'h3b390), .SB(18'h35c16),
    .RWA(4), .RWB(2), .WWA(4), .WWB(2), .WMA("WRITE_FIRST"), .WMB("NO_CHANGE"), .DOA(1), .DOB(1), .SPLIT(1))
    p4 (clk, clk2);
  // 1/18 TDP, READ_FIRST / READ_FIRST, clock B inverted
  pair #(.SEED(64'h0e22103cfc6642e7), .IA(18'h2fade), .IB(18'h1d5fe), .SA(18'h206a0), .SB(18'h1d850),
    .RWA(1), .RWB(18), .WWA(1), .WWB(18), .WMA("READ_FIRST"), .WMB("READ_FIRST"), .DOA(0), .DOB(0),
    .INV(8'h02)) p5 (clk, clk2);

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
    $display("EQUIV ramb18e2_tdp cycles=%0d mismatches=%0d", cycles, p0.mismatches + p1.mismatches + p2.mismatches + p3.mismatches + p4.mismatches + p5.mismatches);
    $finish;
  end
endmodule
