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
  .INIT_00(256'hecad912c5d50a29ceb2046949c2060fe855c3c278649c3c0f7e9842bc46c5ada), \
  .INIT_01(256'haec0d62c849fda359b84e1aef79e57055bd40594a749ba9081b581bb3e69f22c), \
  .INIT_02(256'hef29d06fe3c582c45b04f2f44fcc10dac4bf5e5bbc40aa6ff3a4d47ea2846bf5), \
  .INIT_03(256'h3a7b50883b71042c9222abb096e4ee39f56d54955f7d7b9a7284465b42bb468a), \
  .INIT_04(256'h96db83730a21a5e9f8dd226d0c2e64483694096e920a82ce39143c4e6869ce47), \
  .INIT_05(256'he54f1ef87ca18b908d044a3129e52d08e9593373fb2f1dc8be4bd82a9019648a), \
  .INIT_06(256'h61904981f8b835833a6232e109e7a221ae3f9dd209143489b343d4f4951c7aa9), \
  .INIT_07(256'h89f4cbe808463816d5d478cb2234be77f8bd116c3d44f29d40f9075aedcf1133), \
  .INIT_08(256'hf2fa313e8150aeada51c59ecd9d38cb682fdb3a227b76d1eac74967a1b47fc1d), \
  .INIT_09(256'h9df29b39c90cfded3a228a20b90ea5e8c00cee7c1eb60db09878d34b946478a9), \
  .INIT_0A(256'h864c085da59de375538e6e12646d897f077d875a6c3bb064b4cb31bc6912472e), \
  .INIT_0B(256'haaaed7b171b6cbe0574f4064300c33d4b364a14b03cd7cf33649db291f4320fb), \
  .INIT_0C(256'hfa6db2e9e9c2a1b80571d5e9fe86656c314d96295c06c1350eb6f8e241f62a2b), \
  .INIT_0D(256'hd608f497c8ca4e9ac374900d5ff817de28fd5330c6d8b216e710a79f1793458e), \
  .INIT_0E(256'hdaf820e04fe24382c9c738ffeab09cce73fdb57a0efa7901ef7cece297251df5), \
  .INIT_0F(256'hb6016e34facd55f6ccf94233e50ff32fabe59775160fe5aba24f4b6471d29334), \
  .INIT_10(256'hfdc9bf5fbcb3154c7136d13b97fb334d0ad0433cd9bc86a319a965940ddbd616), \
  .INIT_11(256'h7d89f2ae93fbadfcb13b04c96f0729795e759a90c37db1c72e815865077332d2), \
  .INIT_12(256'h268782bfff67d7eada2bed88f97e6ba502f5d64b3746c784504707a9a356c2f9), \
  .INIT_13(256'h92e93c93ca770194c03457d2be8c89fb1522d19e71b4752b0b8eb368b21c6f7c), \
  .INIT_14(256'h5c0724f2caff33c3d0a18b2208469b3c9034e05892e24d8c4d322f110067757f), \
  .INIT_15(256'h8fcab5d7fe17430a95d8bbaa66f0c5d9b0493c500699fb7b4558200a0366bd3d), \
  .INIT_16(256'h1c89548c5d54f38c7b64084f5b686949375823322b6c1b67d5d66f79de9dc088), \
  .INIT_17(256'h668d0eebc09321fd4d7dc3f890a755b1db67366e5703ee392a8f4676eec7d828), \
  .INIT_18(256'he27ad205c6a6c17669642816ccc3b423d75e7200bec2945b7282bb6db56b0b37), \
  .INIT_19(256'hc27f603e6d625f97a4042ec808106416b38e2e98a91d01fce2f12ad8fa074b30), \
  .INIT_1A(256'hbc2f511897dc39b6163d42dd6ab2bc3ed12bc0574911a45087071d22d0a13563), \
  .INIT_1B(256'hbff8af3b250ae876db49c50f2a1db6ef46b3a0c3fb930205e559ace281b28cdd), \
  .INIT_1C(256'h9ff12c16df24ee2d475c87f68eb542215c06ec2643a80e823151928bc9a0bc9f), \
  .INIT_1D(256'he583458df8bb3686989794937dc33ce9317d3f4186b7bbcfb81d13e5cf3c3704), \
  .INIT_1E(256'h2a33f16dbaf1a3fc90eca66e99f8a795d264007e5f65d2854eed4dcf54dfbf4c), \
  .INIT_1F(256'hacc61581f351faf15e0f02849cd41218eb56292f16b6a29e2c4a0fbe327b0863), \
  .INIT_20(256'h896976ea583044a7c0f4fec3b74a9b2c1f3fcae60f7efd59ebcb0e790fd68be3), \
  .INIT_21(256'h7dabda507c2b0f06a4f4dbe73e66e94f4e4f53954616c4b1dd7b590ad69f1dbe), \
  .INIT_22(256'hd3bd184e25c1a3d538589b8ecb732218f0a84de26f7fa5e9cf59e3cad763f2e3), \
  .INIT_23(256'hb67a9886d4a3014b8a3694f83c6527552a551b68b7f2712b75817cf8e0d75bbc), \
  .INIT_24(256'h45f04ae23e35ff232d0ccfb9cda4588f83cba16f34fc847072627c8fd98d9d8b), \
  .INIT_25(256'h4330400c762e7ce69bd1fa461f84e59c8f8f21e95ccb024f76e8872a662c9e0d), \
  .INIT_26(256'hca6cde4b26d2471a1e4146bddc2b0ede7125207312a6ab454e93a73d4ff21aa1), \
  .INIT_27(256'h89cc20cbaaf72a9a4d87398a4f35331fcf103b18db285fb1791a238719d04582), \
  .INIT_28(256'h19cd14ec25978f4a88d4398ddaa4425c93b1ab6111b9dea6cc6be37cdf7363c6), \
  .INIT_29(256'hb2be0a8dd8b21d155da6a1041b1c3b9b088a898da8a17f83b4345f2781aa0819), \
  .INIT_2A(256'h06e5f4f430d99c4ced2540d16ac4a978ac8a24f678574cc562251f9c427cc532), \
  .INIT_2B(256'h0ea04189a0eedb7d530d44fda0d4665d65812fb283cd3d65110e31a3eb6518d3), \
  .INIT_2C(256'h66dedb3546b1e013a3119e32449a0f9b2048be0200f5eed3eb22cff138d933a2), \
  .INIT_2D(256'h5106e9e46f0b4e7b9bcc8995bf1070690234420bf529f688094d805e6170bc42), \
  .INIT_2E(256'he4a1d8c0a30e957eca3d7aa1279d483113d0a688555316d3a3d12f9cfef2e057), \
  .INIT_2F(256'hd2b332cc89770abaf90cdeac7b07e335eb1cfef9e378608c80b2a2579ec2fac9), \
  .INIT_30(256'heee0b27581af01ed93e5cd8c0fd9cdf6f180f16738ddb19b44c5d2cda1dc852e), \
  .INIT_31(256'h9d13ae7cfc557e1f3e1449e88e48abaf03445ba3a1a7cb47c09547732ff19cb1), \
  .INIT_32(256'h69d6d55802b73bf39cae54631b82873b5dbbcbdd46a5dc7315e3a68d95244dbd), \
  .INIT_33(256'h95ceb53d62a1bcafe9463e03cd238378f1fbc8abbe1477ab295cc076bb03bfcd), \
  .INIT_34(256'hdac44aae9a2cb9d5a2c0a5794f10251dc60511f666318a6f5bf2032408b1ee0a), \
  .INIT_35(256'h0eb8d3866fa30c61241a49b69718caaba9b388c52fda1e68e246a9083d11525d), \
  .INIT_36(256'h558a58ccccc6006a0fceb0964bf5a65e4dfb214d91711c0d5cba681f17730d2a), \
  .INIT_37(256'h99b7304a42952d0fa99e20c89e5dc5b279cc3007a72dfefb1f7aa6d4227cb5f9), \
  .INIT_38(256'he7c818add3816d38722a4462cf2eb98435ee484fb365803f4853fe0ddd1250cb), \
  .INIT_39(256'h726dfdc71f34efc767ad417b5bbbc274c8d397dea3a6bfeb99078234fdb4c13c), \
  .INIT_3A(256'h674a3cce5f39908d9b6e0a6ea11dc7fb5a30065eae1aaa3af807bc0d0243300e), \
  .INIT_3B(256'hf8bb679dd49c019092bf94f056e72a045d5e6a1bc7012febfc11bf29413e0c1a), \
  .INIT_3C(256'hbd51fd8f577ecd08e3848432f6adf74d4d6210734f96e2a333ef2aade6f460ec), \
  .INIT_3D(256'h26606ff558c5f510aff50259993758733d540bc8d08adb8e4ce58d829d31b6e3), \
  .INIT_3E(256'hbf72a03eaec512b834c982debb4e3cc4a2017eae76beb331a53adac641405a4d), \
  .INIT_3F(256'h5ba04e90da212852b6b3fc373ea0fd8d2467bde0381f2892dfeaa2b85833d2e6), \
  .INIT_40(256'h99250191bcdcec14caeaa84604012c280d919d91d6ef339c7364604b25d71e83), \
  .INIT_41(256'h0cdc1988d815ad571d869ee35f7a2d41bb491491309aac859e34e0b607b2381f), \
  .INIT_42(256'h4dd21761a2f00180d459e654c306bf6be4c343bf4099cba503178c47e699c598), \
  .INIT_43(256'h94240b30adf4f3b921972a37827aae4c49e6e6232f4b5696e33fc24bc7968838), \
  .INIT_44(256'h15f4c4482242c98c9851fec0ff8289e0d584f9a3159e767db50d3eaaef51e263), \
  .INIT_45(256'h480408918003f65db70ae8d136010e4a424d4d04d68395c6648503e75149b688), \
  .INIT_46(256'h7aacab6185ca932380082b83141a591b4e95591a2c7d4c0e7f0a8ba3a4816402), \
  .INIT_47(256'hea4ff112515aa75ae2b070f8a108d857160107c5c4ce5a67642e6daa7d69d7bc), \
  .INIT_48(256'h85db9a6e167d08a57d7dd7c8c28464567ab67c2920440452ee64b83defb7c31f), \
  .INIT_49(256'hb314f6ddda144951b260649eaa398ac0530fe580a55595f1b9eb44e798460d46), \
  .INIT_4A(256'h7f51d71e4afd3cd8ce0a0ba978d8408dcc47b32547b4314f406566d3b9555806), \
  .INIT_4B(256'h11944c704a1d19ff437fb2d7c4c9a26820202e8527d689172d3dca96a38d4194), \
  .INIT_4C(256'hc251db7e68515e44a1f3544117e96e6d33a161dc85e4999d78a1d6a5d4d43775), \
  .INIT_4D(256'hda4cdb0e8f0c8eee995276a1568f0cb16b856041fd23109709ffe2e0510181ca), \
  .INIT_4E(256'h076ec612e59e11178b15c5fb0efb5e2c4dcef0b567b3c26c819a518ce2e6f67c), \
  .INIT_4F(256'he37cfc45a0031252b8321a62626815958426bdf5f92c809617e472cf91be2705), \
  .INIT_50(256'h7cd48bfe221d412bf3738a2c15ca9ab9df4fb221bb91815905fc9a07645cb987), \
  .INIT_51(256'he8090a01b35124f641c369dfb56e621778f693ada9864650c90eff3610ec980f), \
  .INIT_52(256'h3e4fef3ffe801af80cce45dbbb92cb78dc3ba9d00d92c1e9650f4ceccc5f9f2b), \
  .INIT_53(256'hffb88bbc9914066db4f6c91897793925c79a63782eaa7e9f60160f56a96f0ee2), \
  .INIT_54(256'h2f4b04bded1f0fc1858d145a7d6b0476b5da5b9c728231a0eab1f829798ce1de), \
  .INIT_55(256'h3b04c374363699ed03c97e7a381d346444655dfc3dc4c94f44b7925a92c07ba3), \
  .INIT_56(256'he79641c87a60bdc326bcd32fa0f99aa717ef0dcd452e5cd9cd1b75f5ff739576), \
  .INIT_57(256'ha02bb4cb3e8bc8c582cc30cf8c0f1c3352e4d0b01a2b7169d7fd92f2f1771f02), \
  .INIT_58(256'h06d4300693a897efb7b1e86ae409eb25f5746077829b6e5efcf453f6b6bee77e), \
  .INIT_59(256'ha9035cd56d6af0834ac0d79aec2097e149cf1cbe78223bd31e82617753639adf), \
  .INIT_5A(256'heb5f9075c151bcc3525252a70b08c3194f2fb0b923a0bf38a173ad671f4d2210), \
  .INIT_5B(256'h84aa9758c1d1540efc47da993944ff7b19501fe7b4d8bada6db10bb54f37e7cc), \
  .INIT_5C(256'h454a2bda4137455e005de7c4e8e3372452ef48fc4855dfef45ab3f2f2528de0f), \
  .INIT_5D(256'hcdb86e083afb2d6ed568845255490baf96113508995b6b01af6b10ed92a78727), \
  .INIT_5E(256'hc1e9b29e0f16901c21d5838f39ec6c8bd31f9a29fc9c655c9e4d00ee4ca0939c), \
  .INIT_5F(256'h5c6ae5de112177f4115cdd125ad6acfb503ecdc729447ccbcdfd4b86e92811aa), \
  .INIT_60(256'h48f8d903dbb7af699854589f53757f7caf0aa4084e13eb46866f7c7caf00ec4e), \
  .INIT_61(256'h29743fed63bc3465cd286ae862ea64530a2be77c6d3f50d854546463a55ee986), \
  .INIT_62(256'h8fa58d4f9372ab5a4d185ca047afcfc66b86a75ce1a4a0da64edb6fc510cfa3e), \
  .INIT_63(256'hcab085a7035d60c04ea91230de4aec1439ad44b68057d8373e0680b7ab36b9ab), \
  .INIT_64(256'h35e4394b2d047cdb2265b7bf56abb8c5bd75aca68e47132b24d1dfe6cfc057a2), \
  .INIT_65(256'h6515137d4c4139f73cb86f26f69363e3c62e13599712c60ee1fd41b0da129870), \
  .INIT_66(256'hea6792baa5a4d8d0a43a6403e286668ca9c8fb681fd97e8ca1bf528ebea06508), \
  .INIT_67(256'h3f56b9a3e83869da72097a8ec317a2b839d1508a96d505cbdf8a15d119ec7b2b), \
  .INIT_68(256'hf021d8ce7778eb23688f49ee0aeb3d1ec1ce90b31833441e26b8dcdc6a81eb50), \
  .INIT_69(256'hd587a381c0efcef0911b3603e9d1a30cbdb2a99bfe6ea04f7ea50880b342f737), \
  .INIT_6A(256'h330543f616dbce4c602ad678f10c2ef93302c68accaccae55e4d78c3c9bdb835), \
  .INIT_6B(256'h216e39e0cccbddb151c306f9beed791fba642d361b0ac84d54b03da461611917), \
  .INIT_6C(256'hfdc5eacd5553e05f9bc31fed90b7cb3fbb774331f5b82f0edb136e7113538280), \
  .INIT_6D(256'h606216dfdebc5c2e160fa3e07d47ec2e229fe745678bf8547a2dbd3724ef949d), \
  .INIT_6E(256'h994373804cab0bac64fafa26e6a5e3b09227ee4a163cbb5852b29704075137b7), \
  .INIT_6F(256'h192c95edcebbcf2d5536e97e26285334e5915b3620269c6fea3e384da7e4cd3b), \
  .INIT_70(256'h0f273c283ab1331faf69dac81181e829d684737e58533febf64ccf206af0c6de), \
  .INIT_71(256'h61c18fe75e6b90baa9d29bf2b8861e655df9cd4baad3252cef1134e92af63e01), \
  .INIT_72(256'h9a21631b7fef8acbace26234af46e6d63bc2e82965f3840e6da46f27b035474e), \
  .INIT_73(256'haff6b06a03c309d02f2ae09633c4bc6c540faf6be291c10ce9906ec164417f91), \
  .INIT_74(256'h14848b7d7edbd5bd7d8e8a0594d58028eb1419feed68e04f044be8833801c070), \
  .INIT_75(256'hb8d2f9194f153054ba88a2aa113c3a641d1af8e13f630f050872f96400095e6d), \
  .INIT_76(256'h880bcb203b33f4780d058b0f7cb82e80f12a3eb3ee4f1ec929bc3cd2dc93d6f4), \
  .INIT_77(256'h10fc03cacdc731533017e235394ca9b55b297c2c21467bad3071629e101873a0), \
  .INIT_78(256'hfb8e7733f7bcea4ef7c2f1fe5e1fe00e48dd199f6f50df4c645ee00590d7f23e), \
  .INIT_79(256'h9885165ffddef3e2124ab4afd6b0ab0449d78ecf5d6957725c317c1dc1f56017), \
  .INIT_7A(256'hecaedb1df3b0d3c3f491d240e70f2d0c44dd46d4f927e96ed35d0cb9a5ca5bef), \
  .INIT_7B(256'h997dab246ab121bfff7dafd974706bd6ac04b33e3f0558af5ec01108f742566c), \
  .INIT_7C(256'h0c25af1d04c5d346d884083448b537146b3cdd63fe38543da1f64e8bc52be6f2), \
  .INIT_7D(256'h3dad8427a9fa54b86f6fddffe88322e1ba5a6dbdef0b9f602555a878ef66ede7), \
  .INIT_7E(256'hab664e1230fda4246015a4bcb3afdf9f55d21c0960d72ac6ae5e64821747c08d), \
  .INIT_7F(256'h54ffc7c32d151c4d20bac540419a506f44b23e5d2051d78bfd5808c71c0fa6ce), \
  .INITP_00(256'h5204c561d0aa6c4ed44c18cf9e1698f3bdcd5f0c1f2c87100b49f0a89e427ff9), \
  .INITP_01(256'h532760542abfa493d4a4f0693405b72e76276765251b0717d9cab13688760522), \
  .INITP_02(256'h0c0897e3b77a3242073fb7d39cd54b70cc0c768ff9d54cff83199b10b8f530d9), \
  .INITP_03(256'hfbcec03ca9bd148516acee51b1bcd74de2434b366136697a95b4bb9b4b0a860a), \
  .INITP_04(256'hedbe03f80fe8ec6d8a840dde96e6d039fca4c901817f23f04b013c3561da2da2), \
  .INITP_05(256'h6aa9f1d5ce27c2e4e25e51168516efb2b54d2ee6dec0d94c11da5513e645af10), \
  .INITP_06(256'h1ff85e2c71bbb34b4d4a327029fa715a25d9f7cb927a08ade191fc1545030400), \
  .INITP_07(256'h7239f7e559f065347775729ee148989231ef16b074bcf86de0e0f8c31783f1a1), \
  .INITP_08(256'h7abfcad70fc8ecd94acb66fa9c0364af68da06bc2e9dd3bcd2c422a56d61c9d7), \
  .INITP_09(256'h58ac68f501abdad850a8e2074f1888dc243b463676f9a7a476894f7cdc6d3219), \
  .INITP_0A(256'h1d7c5c516f44f9f6a35cefab8da93f22344ce783b1034bd20a8e4001e0a2cda9), \
  .INITP_0B(256'h7e10903d71a8744e636c156d6d6831038a37a1997b5b9941c865344985ce01f6), \
  .INITP_0C(256'h8ccfc0c698788af90eb403df3eac96a7e08ac88b9975176ce833b44054bc2591), \
  .INITP_0D(256'h0598c75950a82b6a9fb5939891948745d7188461a50f05d7bb1b857fc2e30ec2), \
  .INITP_0E(256'h65e6410e3bfbda825efd839c7ed9cecfa6a049368291b04060cd35c0369973a0), \
  .INITP_0F(256'h26689fd1930e9e345c62a2d055816d84c1134e4aec40062bff62f279690b895a)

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
  // 36/36 TDP, WRITE_FIRST, no output registers, one clock
  pair #(.SEED(64'hf8424f78be732201), .IA(36'hec36417c9), .IB(36'h8bc88aadb), .SA(36'hb5b6012a9),
    .SB(36'h849a6802), .RWA(36), .RWB(36), .WWA(36), .WWB(36), .WMA("WRITE_FIRST"), .WMB("WRITE_FIRST"),
    .DOA(0), .DOB(0)) p0 (clk, clk2);
  // 36/36 TDP, READ_FIRST, output registers, REGCE priority, inverted pins
  pair #(.SEED(64'h727de450ce1c063f), .IA(36'h49f7d590e), .IB(36'h5de1ef37c), .SA(36'hfde2e6a37),
    .SB(36'h65e5a965a), .RWA(36), .RWB(36), .WWA(36), .WWB(36), .WMA("READ_FIRST"), .WMB("READ_FIRST"),
    .DOA(1), .DOB(1), .RPA("REGCE"), .RPB("REGCE"), .INV(8'hfc)) p1 (clk, clk2);
  // 18/18 TDP, NO_CHANGE, two clocks
  pair #(.SEED(64'he644ec0c060c3b1d), .IA(36'h15ef5189e), .IB(36'h9a5341de0), .SA(36'h5b5a14ff),
    .SB(36'h4618fa5e1), .RWA(18), .RWB(18), .WWA(18), .WWB(18), .WMA("NO_CHANGE"), .WMB("NO_CHANGE"),
    .DOA(1), .DOB(0), .SPLIT(1)) p2 (clk, clk2);
  // 9/9 TDP, WRITE_FIRST / NO_CHANGE
  pair #(.SEED(64'h66c1850e2f1d4869), .IA(36'h37fb556e4), .IB(36'h4885e5834), .SA(36'hfa9ef43a0),
    .SB(36'h4bb44da55), .RWA(9), .RWB(9), .WWA(9), .WWB(9), .WMA("WRITE_FIRST"), .WMB("NO_CHANGE"), .DOA(0),
    .DOB(1)) p3 (clk, clk2);
  // 36/9 TDP, READ_FIRST / WRITE_FIRST, two clocks
  pair #(.SEED(64'hb14c9b588a6ddc85), .IA(36'hf42003c7b), .IB(36'hbcce1bc4a), .SA(36'ha0e623aa2),
    .SB(36'hc06619977), .RWA(36), .RWB(9), .WWA(36), .WWB(9), .WMA("READ_FIRST"), .WMB("WRITE_FIRST"),
    .DOA(0), .DOB(0), .SPLIT(1)) p4 (clk, clk2);
  // 4/1 TDP, WRITE_FIRST / READ_FIRST
  pair #(.SEED(64'h4ff556dbd6e8c0cf), .IA(36'hc39bcd78a), .IB(36'h6fc9ef148), .SA(36'h5b0db735c),
    .SB(36'he4e5eae89), .RWA(4), .RWB(1), .WWA(4), .WWB(1), .WMA("WRITE_FIRST"), .WMB("READ_FIRST"),
    .DOA(1), .DOB(0)) p5 (clk, clk2);
  // 2/18 TDP, NO_CHANGE / WRITE_FIRST, clock A inverted
  pair #(.SEED(64'hb628300e02ab2391), .IA(36'he9a2f02f1), .IB(36'h20d2718aa), .SA(36'h650648131),
    .SB(36'hfcc21612b), .RWA(2), .RWB(18), .WWA(2), .WWB(18), .WMA("NO_CHANGE"), .WMB("WRITE_FIRST"),
    .DOA(0), .DOB(1), .INV(8'h01)) p6 (clk, clk2);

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
    $display("EQUIV ramb36e2_tdp cycles=%0d mismatches=%0d", cycles, p0.mismatches + p1.mismatches + p2.mismatches + p3.mismatches + p4.mismatches + p5.mismatches + p6.mismatches);
    $finish;
  end
endmodule
