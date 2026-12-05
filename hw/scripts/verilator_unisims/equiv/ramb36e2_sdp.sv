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

// RAMB36E2 against the UNISIM model, one instance pair per configuration.
// The reference runs with SIM_COLLISION_CHECK="NONE": with collision checks on,
// UNISIM drives X on same-edge read/write collisions, which the model resolves
// as read-old-data. Same-edge writes from both ports to one word are undefined
// in hardware and are not generated.

`timescale 1ns/1ps
`define VX_INITS \
  .INIT_00(256'h70144b8a6607118b660e8051c59103c3bfbd22b1215ef62a9d8ab392e9b37cd8), \
  .INIT_01(256'h9e34d84920b8c403f03e9891bb9a7aff6c3d3326ed3ac94804f46a77e4de394f), \
  .INIT_02(256'h6167e3f25ca60e4efc2b22b79d6a0d95f296e560e6fdf5989ecb4b642a762483), \
  .INIT_03(256'h82f891e68a0e72ae77a5977006bd3e9d6b2b727f4eff8145fb7d6ed2967b3366), \
  .INIT_04(256'hf01928b7c8a671571d5ae936d7b1ff520c2eee6f4c22de0362631d7d1163be77), \
  .INIT_05(256'h676643159117387a7b4e990fe07896bb05b7981ff9ba12ba2ef9c602e1f26c51), \
  .INIT_06(256'hf647181837141eab5f84f98e89099b0d7f86118ad5fd97feb2ffc0894d4f029c), \
  .INIT_07(256'h20027b837ca9c27462dc2a68a3e987001cefe89e308067c3bb730acb8087cc5c), \
  .INIT_08(256'h39ae27ea959a09ed0ce15735870a97d7664723d407325c2473867c53311b0d7c), \
  .INIT_09(256'h3ca08e2d2756121713e88bf58601b0e204984f0c5341f16e2f6223e14cac1b5c), \
  .INIT_0A(256'h0fd438e37b9bab19f2cd85f035f1e514e39e48836140b9475ccdc34e540da703), \
  .INIT_0B(256'h8ba8ccce379a01369193433841450b0d8d2edb2cd6f24360217719dfc72afd4a), \
  .INIT_0C(256'he69b3609058a937a40c0abc0dbc5f8a94c590cd52650249f1e492ab0bf6b36e7), \
  .INIT_0D(256'h392d540c4e72442359a0e3c839f6a5d608d1161b3f315ead1ce4c9d4a47e9a71), \
  .INIT_0E(256'h6dc1f2f9381855ef46ec17e8ea7b97761d0769812e8db7191ba85643d176aa8b), \
  .INIT_0F(256'h675b24acae5aa7fbb33a78884dd9a247c747b2846cfce0b20e599cae275e6505), \
  .INIT_10(256'he57e275ef909f5ac20fa30bb2004f867ab4f22a15dce4698ffc649f9439e462a), \
  .INIT_11(256'h0a1943106e980005df9f3a2b19e7a92fb178f4cc7b3ba904660b35817d4f2737), \
  .INIT_12(256'h9622ee334f35cedcb1e6b73ebe104ae5433cbde4dee4b6cfe42472baba8c8a89), \
  .INIT_13(256'hc6e596f9c587f1f44dff98ad04d1efb0607335c9ea64b0b45d2ca1dd47825898), \
  .INIT_14(256'h48a03c72700f6be0bda77f01b24b21ac39dc1ecd1151459a5851b26680c6b098), \
  .INIT_15(256'hf96e8531f658e9387fa3c17793a48f57b7c71011d6bd3190be16f30e7cc5572d), \
  .INIT_16(256'h71c5784619eda21beac14af0f1951158258bdbb243f8be1bb07fada4fd853e05), \
  .INIT_17(256'h63b3b0bfcf1225c9b75222ed658b6ac15c5bad0fe598809a4849b1da3574b0e5), \
  .INIT_18(256'h75b8612ee4fac9c733ebba8c4b8643c19298d4dec04565f8f835cb50b803df93), \
  .INIT_19(256'hfcf79396c272385e541f4e3e1297975562f06de976b07103c3795bd61c012b7f), \
  .INIT_1A(256'h578df69f8015d2f1a26221c00705cc5b3847c768af4d963c89d6f84d8d487ba7), \
  .INIT_1B(256'h33a5fd238afb35f08f2cc989bb55fe10f3f0a19a1aae3ee44e1d47168d70325c), \
  .INIT_1C(256'h5765692a7681014d47b5149400eb4516a311e02a9fe6254926ebd723e6403179), \
  .INIT_1D(256'hf54970e6c93b1e942e49da45c9514eacbee005358caf43df9b4466e4a1031eb7), \
  .INIT_1E(256'hc25720d2e49fe98e5a900041c643f6ca0fd6e9b97072a51f4d1225cf4ff4af16), \
  .INIT_1F(256'hc8ffe5181dbfe895b8fc8ffaf2c9143b9573875d65cb3d7fc7894479cbe7823b), \
  .INIT_20(256'h0f96bc6628ff5e5c9615b6572d7dafc7310fe62db8eebb5165de99234fe91d76), \
  .INIT_21(256'h7806b5510e1c1b9c850f316acc54bffbd0721334ae3a4acd9c90cb377e8794f2), \
  .INIT_22(256'hdca9738817345ac883e1190ff08dd070827232694fa3f6f09207d8f57030d0b1), \
  .INIT_23(256'hf89906cd7a08765a330cde15f685b78a0c7cf3271f50b9676056f780c947ec93), \
  .INIT_24(256'h9b189174519044cd7ed49fc1366a04a7b789ffdbf387151ded345ff496f9455d), \
  .INIT_25(256'h44a2eac21111c6f9699e11d729d113435f17390fe59f0a6db12dfd6dcf5ec67d), \
  .INIT_26(256'h97337a1b24b832b676e9e712a41aceafdf909993ecf4b7faca5a09513d03c99c), \
  .INIT_27(256'h1de698fa174b27d2672b95ee2f0083c73420f757b8a2c52af32aeef16982950e), \
  .INIT_28(256'h172d2ba7e003b7d5b5e9d4950980038c98f68dc2b7268b5ff66cb110b250f23e), \
  .INIT_29(256'h34c32f8d725ab0077e3da40456e8fd6b97881910e7575ff4e9d048197eb3a2bf), \
  .INIT_2A(256'h2d0d9f185c10b7c01118cb2de55f6d2890dae37c7482c11cbbecd78f1b4f90a6), \
  .INIT_2B(256'hba1fc4231c1ad4ec43f4803a45d152680b24d9de3a73db386884d49579e0a4c5), \
  .INIT_2C(256'hdc7f1dcaa5e6a237d435f4bf82b4d40257a02eb127d03f7366bcb2f5e3673079), \
  .INIT_2D(256'h7a9f7dbabfdc2f659d0c89553849a2ece36ab8db319a4b16ebadcd7fe4d09e09), \
  .INIT_2E(256'h36c77fe9c31f468509cda3805df03da36307b6c8aec95fd2d22bb04dd72a0465), \
  .INIT_2F(256'he3f534777deb0df811b9784203a767ee0d5d5fc7a5d4eaa0a12240320bf1c588), \
  .INIT_30(256'hd48df916ca33621e0db44d1a7e75e26299812da84a0645ceb013685aedc30131), \
  .INIT_31(256'h05648e54e7205687bc8dd82c58cb37a7fd93b8cf940515a8a08c8af1443b4f38), \
  .INIT_32(256'h5535b35d5c29a227f7eb75494eb4714586f4e86f57c4c86ed926b3e1dbab68be), \
  .INIT_33(256'h3e81f6a7c8a0aa987b4868b18498e6d8c63af36bf1059cb0eaf6b254b5d69ff1), \
  .INIT_34(256'he818e997f17a6625530681d473783bb81fc1038eb6c79509823ce83ab3bf84ad), \
  .INIT_35(256'h7432cc2df2cc211fb5bdbd687491d83d308ac8d8e62499aef0115184fa74bee1), \
  .INIT_36(256'h9fc9003cb2c539caec9d7882a80ab6a41576681ace0653ae78c3e4d1fef5f5f8), \
  .INIT_37(256'h3073a8d715b3f41a7098f8787de5ef35b58ad2e6bee0ba405344a160ada923b6), \
  .INIT_38(256'h6f40edf87191f4aee0d02cce9e4e95f64da1a6b88ba16cd16912e5997c032e6d), \
  .INIT_39(256'ha5e9c5ed86ca995608dcba764d0c3509e871ecc40ce5339b38b71ac7ae11ef8c), \
  .INIT_3A(256'h067eca973850f5be69ec190a8e5b0b8ec456e3ef40f246cd6b977a35493b8258), \
  .INIT_3B(256'h36108fb19c4ffe78c7d853facf2b9d7c880fda34d0fd1b8df56026082e818515), \
  .INIT_3C(256'hd55ded259522b228286bfdef2d5b162d90ef65dfeb0b4c77d5a6ea5595518dc6), \
  .INIT_3D(256'h458604f53a7fa5bd130cc7a2ba30b3504d2ea818c5fcecf9ce2e169cc23d2573), \
  .INIT_3E(256'h61a9e785f80d491b8a41d33acb14c16a4a967938bffc58a338c89456efa47313), \
  .INIT_3F(256'h78e8a092e81da4707139b212528ffc6c479b10577589600a462107cb3ad9312b), \
  .INIT_40(256'hc3b826cc9c009bec2f698f454de3c253f8704e0eff8512defea65d681a98ba3b), \
  .INIT_41(256'h179b12040b2f382b1ed6b721ddbfed0584571736de2dfa05c6c7ad96a009f4fd), \
  .INIT_42(256'h89e5b85a39ac96e34ff2922bcfc6a5e329d1acf9a86f275588da2314a2add768), \
  .INIT_43(256'h7ea5685eec7e6fb3a7d246d7d0c242583371db5c3eb1520d43add6a87e133535), \
  .INIT_44(256'heb1dfbf62f1bf6469a50cf14a9afdd660527e2aafc8f4b0ccbdc52429f61661c), \
  .INIT_45(256'h22a4458e81edec4675d6ecb846c9af5755851c285a6f0949e5a500112bf243b6), \
  .INIT_46(256'ha374d3b98c51bbfac8a5e468db43c795d7a67f363f1565adf2d2fab616cc6daa), \
  .INIT_47(256'h6faaa482b2aff63b92ff51365849cfe0f0a031d8bfbdf27321f9edcb867e2be4), \
  .INIT_48(256'h010bf55fa703fadded0841670389313838d43ad78c4a40e4283a4e2c67826289), \
  .INIT_49(256'h0e61bac40d0c46a5df923119dae2c937f2517fe5ff815b0e6f9e7ed9f83a327b), \
  .INIT_4A(256'h55b16cf6c9136b6fc6e2617d97bc4a9b12bae603a4d9ed9b372710087da49bec), \
  .INIT_4B(256'h3a9e153c40a61c8473d387e195834c125f6c99910e0d395a5dda5ad16fc7610c), \
  .INIT_4C(256'h5b2f1104e4e19a4158e47837b838bf05048aca7e8bc7f6f1de7205b5c4c6ae8c), \
  .INIT_4D(256'h56206f0e6c3b99bc2a02af1f2cefc1890fe73737e8b984772437eadc7f6f5256), \
  .INIT_4E(256'h1cc8acaf9c8f84f69f9aabb590f799fc2102c6870d6a8a31c8bfca575443412e), \
  .INIT_4F(256'hca6ce7ea2b2bc6cdb57ac2f9f4a31747850848c36e3101c8324dc13dd0c319a6), \
  .INIT_50(256'hb5f1bd66d2a885c1b447e0daf211e2e6ffe1931d13ce151fc522b3629f5d0716), \
  .INIT_51(256'h9e4cc3143c4d120ccb3546f5e25a41536bf39cd0a8ad95e99ed988302eb917fd), \
  .INIT_52(256'h1d7298acf95ed508928838b233d49924956227c27c0134daa43f32e654ba8bd2), \
  .INIT_53(256'hcd34cf6fa7051f6a75b42b4a027e83c0d09e62e9896b40e41fa731f8f37121ee), \
  .INIT_54(256'h0faa7af120bdba32fc6a2114d5b38446dcf4ab37846aba248ad2d78b27181603), \
  .INIT_55(256'hb64dc7c45288bb7bb6517350f523f044272cb3f7d9a47ed3f03c6cbda3bc8bde), \
  .INIT_56(256'h22521977d8b4651eaa4abfaf6aeef12dba9c15b2bac6bb0d29f1e46c866c504a), \
  .INIT_57(256'he80d4db588f92e8257339256b478c54085e93ffe2ef73a69e8b55ed8d85cd873), \
  .INIT_58(256'hcd4c6868ab42333fa30bd948e22d9e9fc99376c2904687161692e984a59b9c14), \
  .INIT_59(256'hab8d83a82b561add4787fe0f357acee71b98cbb4c521acc9ebfea3f19b20397c), \
  .INIT_5A(256'h555d3386b3af5c287e9d25f7c5295f9f8970998a8ac8e807ab9222ca21621528), \
  .INIT_5B(256'h087c4572c746ac83dbd2f8ca786ecfc18de001f03090501ce5024be19b20a954), \
  .INIT_5C(256'h30350a86f282f836732c91098484740931a0cb4872c9257ae205542bbbdda0bf), \
  .INIT_5D(256'hb0c9cc7e0334f4d32f2c6c7ac78b9666fad956911baea423136584b35c63101b), \
  .INIT_5E(256'ha7ea3adab16370dc7ca08e11d504296123de96875cfa986565af86f7553a4b97), \
  .INIT_5F(256'hc5e41d84ec87fca30008cdfb57d124518407899b7c8818810b7ee47bb72d1add), \
  .INIT_60(256'h0c6759e1d07f2ba8ef3bc529574b9c4d08f6dc407649543000fe9ce10b29d1b9), \
  .INIT_61(256'h78b53595b94871f23f31f5149113791cce0679c0788b1cb9b38d687c55045743), \
  .INIT_62(256'h623e48c4cf2faff064e2906130917a123d26ac4f7a3e777530241153770df7fe), \
  .INIT_63(256'h898a22227bfd163a57d88bbda460f36bb2f31e98e6b2f1719bc5c489aaeb4737), \
  .INIT_64(256'h08bad4614973b965ab03564f21d5313e32578c220d74b41456588134969b097b), \
  .INIT_65(256'h6e3f5809c0769385210693a03e36d426600fe5674b0fcbdb25d8fb95ee3ce04e), \
  .INIT_66(256'h99ebe2f143e3093cb9a75bb180a02e1b29ffee6a9619f8e66b8178fb2d325716), \
  .INIT_67(256'h4e104bcc2ad55a6a9c59fc67c253bcefa78f33af84c4174186af925e0d44a610), \
  .INIT_68(256'h72171047597171beb257e9a6f5c55ff4a40234f0358c5b4db04ba788b486d728), \
  .INIT_69(256'h95e5f3ff4ee27a5a2a92bb934b4441e8834b4134dbbc26132c65858738d6ce33), \
  .INIT_6A(256'h569b2edc5cce7b4d149ece333deedcb64b38782f09eba50b2274a777abe1646b), \
  .INIT_6B(256'hd21b585c361c7a951a52be3de5a39ca49cd25d970f9bbc7d67eae21c9335a5c4), \
  .INIT_6C(256'h943a138d41130542e319c93e744b8d0aa91f68e20834b35a167f2090c81bc624), \
  .INIT_6D(256'hbd02258aac652f66c1bc04d0df394ca399ffae2863f879a47fdc1ddaf8f70dfb), \
  .INIT_6E(256'h26612d20d2fcfc6d63b6a1c6acfe58f6ce105b3429afd712a445f3721ae0f2e3), \
  .INIT_6F(256'hc4ee0c33b0a4ae060d33493f25274a456097afa9f05c2d3a661467f247ae5f32), \
  .INIT_70(256'h514dafd18c5fe08539fbdb82ec4d0f17cf30eee0f837035c7f609fff90972471), \
  .INIT_71(256'hd4b085d8b39dc727208640f75c68ce0a5b845805fb3fe6816453f89036de2133), \
  .INIT_72(256'hb389d52135dbd473d73e8067f1215a2bd559f810c232cace9afc60980cf763e5), \
  .INIT_73(256'h9be3cd8103721b2da762f4122acc079ec17cea29982b900c06bb8b9801a53447), \
  .INIT_74(256'h86984ccc11626f9cbc2cf5c04973fe619e06a96742ba0de3b6c076af97fdee46), \
  .INIT_75(256'h828f718633a1cebb6a9bc36e635f9b828dd35903033b131af476c4ba71ed7d65), \
  .INIT_76(256'h138ed07ffd72dff5bbd1a3a2473dbcd66404a8cec63190f8958f96e97bfbb795), \
  .INIT_77(256'h2c742cbd60b373f3843b2f3eddc10d9d214ae7e60fef07d34b84f972cf7c09f9), \
  .INIT_78(256'h327309aa57cdf9773647807212e3776705b718dad17e955ed12f1f4ea21bc702), \
  .INIT_79(256'h0a15dc182f55bfa044f477c9c7493d5227013f0445c01fb09f3260880761c640), \
  .INIT_7A(256'h9a51046a0d4e1d0973e28784d466f395d8391b407f0f9663242232dc4783a235), \
  .INIT_7B(256'hc3ad5059bf5286c9e2121beef3005da657c91c52c4ef425bd73a16f21cecdd81), \
  .INIT_7C(256'h0419e36aed9e9d7f8216c286d9cbf3dca3b6fb313dddd4ce436ca02073dc02ad), \
  .INIT_7D(256'hcaff17ce441128c9c2869bfb5bdd3037d78170e826780c67c31fce9391eb2769), \
  .INIT_7E(256'h7dc41e950147680da154182f2eb10c0dbf6866d8484fcc4f5c15c78bb8e5634e), \
  .INIT_7F(256'h68bdaf3f7beddf50656997e04775bcab50b479632f3fd09199052a6e9b6f1f22), \
  .INITP_00(256'h70a75d20d7e96245b2cefd657e5323af897ed2bfca29f7eaa5400a9ab7444c07), \
  .INITP_01(256'h9b94eca6402c702c7c41a6505a3ce79d39aa1e9de33e96b220f56f3cd5f215c7), \
  .INITP_02(256'h5f28918e3fe7c66498fd3febdd20afd01e50c4b4020d09f36e149d08d8981194), \
  .INITP_03(256'h0f958eb5d3a9fb3fe406bdeee79fb6987abfe86b74f55202811f95196885b939), \
  .INITP_04(256'h7f2ecc204c97ecb252bab4fd273c6ac77750800e5af7dcdf2d88972371aa222b), \
  .INITP_05(256'hea435d16242d7f01e3908d234554f8647a8ae2cb8159325629155b5b4e66157b), \
  .INITP_06(256'h7bd62f3c8f37ef7135616ecc9960bf4f337f223ebdbe82481f34e573041b4fd6), \
  .INITP_07(256'h83db48b19371adf471fa13de8d29618573f39e50fba7daff13ccd85caaa28600), \
  .INITP_08(256'h4c939c6fcd9a5447d2c945f959954e92d7b851c06afc2398b24eb9f096aacc22), \
  .INITP_09(256'h645047f93c5d3e5378a23e4ea9becd0d80bde93288dac56e39843577a0af807b), \
  .INITP_0A(256'hcf4262aeacc0b3390f9ecd2efe72960c8a04f1eec8d4e10d91559630e24ffbfb), \
  .INITP_0B(256'hdb9b6d174d761e529581a95c2c25b9c7a6a95c9de20835537ed60d6dd3eb2fd3), \
  .INITP_0C(256'h1f06e94b2320a69a3a25cc54870831b0dd4c0710b085b4eef3d0053c8e743ddc), \
  .INITP_0D(256'h75bc4a381375e82483460a64a67fdf7c62d504df002c7711be16dfeaea2481dd), \
  .INITP_0E(256'h13e5446cf6cdf3649c21ba3cf29a68478fe6c3741a4b5fa6250819dd5e6d7e6d), \
  .INITP_0F(256'ha15f5f12cad6cefbcb0621b7c445c66d0a171657a872600efd8661231a3181be)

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
  parameter [35:0] IA = 0, parameter [35:0] IB = 0,
  parameter [35:0] SA = 0, parameter [35:0] SB = 0
) (input clk, input clk2);
  reg [63:0] state = SEED;
  function automatic [63:0] rnd();
    state = state ^ (state << 13);
    state = state ^ (state >> 7);
    state = state ^ (state << 17);
    return state;
  endfunction

  localparam integer MAXW = 72;
  localparam SDP_RD = (RWA == MAXW);
  localparam SDP = SDP_RD || (WWB == MAXW);
  localparam SAME_EDGE = (SPLIT == 0) && (INV[0] == INV[1]);
  localparam integer DBA = (RWA == 0) ? 1 : (RWA < 9) ? RWA : RWA / 9 * 8;
  localparam integer DBB = (RWB == 0) ? 1 : (RWB < 9) ? RWB : RWB / 9 * 8;
  localparam [31:0] MDA = SDP_RD ? '1 : ({32{1'b1}} >> (32 - DBA));
  localparam [31:0] MDB = SDP_RD ? '1 : ({32{1'b1}} >> (32 - DBB));
  localparam [3:0] MPA = SDP_RD ? '1 : (RWA >= 9) ? ({4{1'b1}} >> (4 - DBA / 8)) : '0;
  localparam [3:0] MPB = SDP_RD ? '1 : (RWB >= 9) ? ({4{1'b1}} >> (4 - DBB / 8)) : '0;

  integer cycles, mismatches = 0;
  wire clkb = SPLIT ? clk2 : clk;
  reg [14:0] addra, addrb;
  reg [31:0] dina, dinb;
  reg [3:0] dinpa, dinpb, wea;
  reg [7:0] webwe;
  reg ena, enb, rstrama, rstramb, rstrega, rstregb, regcea, regceb;
  wire [31:0] doutadout_ref, doutadout_dut;
  wire [31:0] doutbdout_ref, doutbdout_dut;
  wire [3:0] doutpadoutp_ref, doutpadoutp_dut;
  wire [3:0] doutpbdoutp_ref, doutpbdoutp_dut;
  wire [31:0] casdouta_ref, casdouta_dut;
  wire [31:0] casdoutb_ref, casdoutb_dut;
  wire [3:0] casdoutpa_ref, casdoutpa_dut;
  wire [3:0] casdoutpb_ref, casdoutpb_dut;
  wire [0:0] casoutdbiterr_ref, casoutdbiterr_dut;
  wire [0:0] casoutsbiterr_ref, casoutsbiterr_dut;
  wire [0:0] dbiterr_ref, dbiterr_dut;
  wire [0:0] sbiterr_ref, sbiterr_dut;
  wire [7:0] eccparity_ref, eccparity_dut;
  wire [8:0] rdaddrecc_ref, rdaddrecc_dut;
  RAMB36E2 #(`VX_INITS,
    .READ_WIDTH_A(RWA), .READ_WIDTH_B(RWB), .WRITE_WIDTH_A(WWA), .WRITE_WIDTH_B(WWB),
    .WRITE_MODE_A(WMA), .WRITE_MODE_B(WMB), .DOA_REG(DOA), .DOB_REG(DOB),
    .RSTREG_PRIORITY_A(RPA), .RSTREG_PRIORITY_B(RPB), .INIT_A(IA), .INIT_B(IB), .SRVAL_A(SA), .SRVAL_B(SB),
    .IS_CLKARDCLK_INVERTED(INV[0]), .IS_CLKBWRCLK_INVERTED(INV[1]), .IS_ENARDEN_INVERTED(INV[2]),
    .IS_ENBWREN_INVERTED(INV[3]), .IS_RSTRAMARSTRAM_INVERTED(INV[4]), .IS_RSTRAMB_INVERTED(INV[5]),
    .IS_RSTREGARSTREG_INVERTED(INV[6]), .IS_RSTREGB_INVERTED(INV[7]), .SIM_COLLISION_CHECK("NONE")
  ) u_ref (
    .DOUTADOUT(doutadout_ref), .DOUTBDOUT(doutbdout_ref), .DOUTPADOUTP(doutpadoutp_ref), .DOUTPBDOUTP(doutpbdoutp_ref),
    .CASDOUTA(casdouta_ref), .CASDOUTB(casdoutb_ref), .CASDOUTPA(casdoutpa_ref), .CASDOUTPB(casdoutpb_ref),
    .CASOUTDBITERR(casoutdbiterr_ref), .CASOUTSBITERR(casoutsbiterr_ref), .DBITERR(dbiterr_ref), .SBITERR(sbiterr_ref),
    .ECCPARITY(eccparity_ref), .RDADDRECC(rdaddrecc_ref), .ADDRARDADDR(addra), .ADDRBWRADDR(addrb),
    .ADDRENA(1'b1), .ADDRENB(1'b1), .CASDIMUXA(1'b0), .CASDIMUXB(1'b0),
    .CASDINA('0), .CASDINB('0), .CASDINPA('0), .CASDINPB('0),
    .CASDOMUXA(1'b0), .CASDOMUXB(1'b0), .CASDOMUXEN_A(1'b1), .CASDOMUXEN_B(1'b1),
    .CASOREGIMUXA(1'b0), .CASOREGIMUXB(1'b0), .CASOREGIMUXEN_A(1'b1), .CASOREGIMUXEN_B(1'b1),
    .CLKARDCLK(clk), .CLKBWRCLK(clkb), .DINADIN(dina), .DINBDIN(dinb),
    .DINPADINP(dinpa), .DINPBDINP(dinpb), .ENARDEN(ena), .ENBWREN(enb),
    .REGCEAREGCE(regcea), .REGCEB(regceb), .RSTRAMARSTRAM(rstrama), .RSTRAMB(rstramb),
    .RSTREGARSTREG(rstrega), .RSTREGB(rstregb), .SLEEP(1'b0), .WEA(wea),
    .WEBWE(webwe), .CASINDBITERR(1'b0), .CASINSBITERR(1'b0), .ECCPIPECE(1'b1),
    .INJECTDBITERR(1'b0), .INJECTSBITERR(1'b0));
  VXM_RAMB36E2 #(`VX_INITS,
    .READ_WIDTH_A(RWA), .READ_WIDTH_B(RWB), .WRITE_WIDTH_A(WWA), .WRITE_WIDTH_B(WWB),
    .WRITE_MODE_A(WMA), .WRITE_MODE_B(WMB), .DOA_REG(DOA), .DOB_REG(DOB),
    .RSTREG_PRIORITY_A(RPA), .RSTREG_PRIORITY_B(RPB), .INIT_A(IA), .INIT_B(IB), .SRVAL_A(SA), .SRVAL_B(SB),
    .IS_CLKARDCLK_INVERTED(INV[0]), .IS_CLKBWRCLK_INVERTED(INV[1]), .IS_ENARDEN_INVERTED(INV[2]),
    .IS_ENBWREN_INVERTED(INV[3]), .IS_RSTRAMARSTRAM_INVERTED(INV[4]), .IS_RSTRAMB_INVERTED(INV[5]),
    .IS_RSTREGARSTREG_INVERTED(INV[6]), .IS_RSTREGB_INVERTED(INV[7]), .SIM_COLLISION_CHECK("ALL")
  ) u_dut (
    .DOUTADOUT(doutadout_dut), .DOUTBDOUT(doutbdout_dut), .DOUTPADOUTP(doutpadoutp_dut), .DOUTPBDOUTP(doutpbdoutp_dut),
    .CASDOUTA(casdouta_dut), .CASDOUTB(casdoutb_dut), .CASDOUTPA(casdoutpa_dut), .CASDOUTPB(casdoutpb_dut),
    .CASOUTDBITERR(casoutdbiterr_dut), .CASOUTSBITERR(casoutsbiterr_dut), .DBITERR(dbiterr_dut), .SBITERR(sbiterr_dut),
    .ECCPARITY(eccparity_dut), .RDADDRECC(rdaddrecc_dut), .ADDRARDADDR(addra), .ADDRBWRADDR(addrb),
    .ADDRENA(1'b1), .ADDRENB(1'b1), .CASDIMUXA(1'b0), .CASDIMUXB(1'b0),
    .CASDINA('0), .CASDINB('0), .CASDINPA('0), .CASDINPB('0),
    .CASDOMUXA(1'b0), .CASDOMUXB(1'b0), .CASDOMUXEN_A(1'b1), .CASDOMUXEN_B(1'b1),
    .CASOREGIMUXA(1'b0), .CASOREGIMUXB(1'b0), .CASOREGIMUXEN_A(1'b1), .CASOREGIMUXEN_B(1'b1),
    .CLKARDCLK(clk), .CLKBWRCLK(clkb), .DINADIN(dina), .DINBDIN(dinb),
    .DINPADINP(dinpa), .DINPBDINP(dinpb), .ENARDEN(ena), .ENBWREN(enb),
    .REGCEAREGCE(regcea), .REGCEB(regceb), .RSTRAMARSTRAM(rstrama), .RSTRAMB(rstramb),
    .RSTREGARSTREG(rstrega), .RSTREGB(rstregb), .SLEEP(1'b0), .WEA(wea),
    .WEBWE(webwe), .CASINDBITERR(1'b0), .CASINSBITERR(1'b0), .ECCPIPECE(1'b1),
    .INJECTDBITERR(1'b0), .INJECTSBITERR(1'b0));
  wire [164:0] got_ref = {doutbdout_ref & MDB, doutadout_ref & MDA, doutpbdoutp_ref & MPB, doutpadoutp_ref & MPA,
                casdouta_ref, casdoutb_ref, casdoutpa_ref, casdoutpb_ref, casoutdbiterr_ref, casoutsbiterr_ref, dbiterr_ref, sbiterr_ref, eccparity_ref, rdaddrecc_ref};
  wire [$bits(got_ref)-1:0] got_dut = {doutbdout_dut & MDB, doutadout_dut & MDA, doutpbdoutp_dut & MPB, doutpadoutp_dut & MPA,
                casdouta_dut, casdoutb_dut, casdoutpa_dut, casdoutpb_dut, casoutdbiterr_dut, casoutsbiterr_dut, dbiterr_dut, sbiterr_dut, eccparity_dut, rdaddrecc_dut};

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
    addra = r[14:0];
    r = rnd();
    if (r[1:0] != 0) addra = addra & 15'h41ff;
    r = rnd();
    addrb = r[14:0];
    r = rnd();
    if (r[1:0] != 0) addrb = addrb & 15'h41ff;
    r = rnd();
    {dinpa, dina} = r[35:0];
    r = rnd();
    {dinpb, dinb} = r[35:0];
    r = rnd();
    wea = r[3:0] & {4{r[60]}};
    webwe = r[15:8] & {8{r[61]}};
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
    wr_b = (enb ^ INV[3]) && (SDP ? (|webwe) : (|webwe[3:0]));
    if (SAME_EDGE && wr_a && wr_b) addrb[14] = ~addra[14];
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
  // 72-bit SDP, READ_FIRST, output register, one clock
  pair #(.SEED(64'hec86f7f7ad506bc7), .IA(36'hd3895e213), .IB(36'hc163ab25), .SA(36'hd7419a378),
    .SB(36'hd780dc260), .RWA(72), .RWB(0), .WWA(0), .WWB(72), .WMA("READ_FIRST"), .WMB("READ_FIRST"),
    .DOA(1), .DOB(1)) p0 (clk, clk2);
  // 72-bit SDP, NO_CHANGE, no output register, two clocks
  pair #(.SEED(64'he283afc3ad20cde3), .IA(36'haf2ca4f0d), .IB(36'h515fc9933), .SA(36'h6aad71b2e),
    .SB(36'h667c4e1e5), .RWA(72), .RWB(0), .WWA(0), .WWB(72), .WMA("NO_CHANGE"), .WMB("NO_CHANGE"), .DOA(0),
    .DOB(0), .SPLIT(1)) p1 (clk, clk2);
  // 72-bit SDP, WRITE_FIRST, REGCE priority, every pin inverted
  pair #(.SEED(64'h783621b9db3244cf), .IA(36'h31839ee50), .IB(36'h814929d87), .SA(36'h21456256d),
    .SB(36'hffd612824), .RWA(72), .RWB(0), .WWA(0), .WWB(72), .WMA("WRITE_FIRST"), .WMB("WRITE_FIRST"),
    .DOA(1), .DOB(1), .RPA("REGCE"), .RPB("REGCE"), .INV(8'hff)) p2 (clk, clk2);
  // 72-bit read / 36-bit write
  pair #(.SEED(64'he536c6a582538073), .IA(36'h1c73d8937), .IB(36'h232c7cef7), .SA(36'ha90ca011e),
    .SB(36'hf743e200a), .RWA(72), .RWB(0), .WWA(0), .WWB(36), .WMA("READ_FIRST"), .WMB("READ_FIRST"),
    .DOA(0), .DOB(0)) p3 (clk, clk2);
  // 36-bit read / 72-bit write
  pair #(.SEED(64'hef1c5c8de631debd), .IA(36'heb31d5309), .IB(36'h5d0625c91), .SA(36'h84ce1f701),
    .SB(36'h504394d6b), .RWA(36), .RWB(0), .WWA(0), .WWB(72), .WMA("READ_FIRST"), .WMB("READ_FIRST"),
    .DOA(1), .DOB(0), .SPLIT(1)) p4 (clk, clk2);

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
    $display("EQUIV ramb36e2_sdp cycles=%0d mismatches=%0d", cycles, p0.mismatches + p1.mismatches + p2.mismatches + p3.mismatches + p4.mismatches);
    $finish;
  end
endmodule
