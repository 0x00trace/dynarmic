/* This file is part of the dynarmic project.
 * Copyright (c) 2026 0x00trace
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

// Pointer authentication (FEAT_PAuth) as a CPU runs it with the authentication keys disabled:
// the PAC instructions leave the pointer unchanged, the AUT instructions always succeed, and
// the combined forms branch or load as their plain forms do.
//
// The forms in the hint space (PACIASP, AUTIBSP, XPACLRI and the others) are decoded as HINT.

static bool SignOrAuthenticate(TranslatorVisitor& v, bool Z, Reg Rn) {
    if (Z && Rn != Reg::R31) {
        return v.UnallocatedEncoding();
    }
    return true;
}

bool TranslatorVisitor::PACIA_1(bool Z, Reg Rn, Reg /*Rd*/) {
    return SignOrAuthenticate(*this, Z, Rn);
}

bool TranslatorVisitor::PACIB_1(bool Z, Reg Rn, Reg /*Rd*/) {
    return SignOrAuthenticate(*this, Z, Rn);
}

bool TranslatorVisitor::PACDA(bool Z, Reg Rn, Reg /*Rd*/) {
    return SignOrAuthenticate(*this, Z, Rn);
}

bool TranslatorVisitor::PACDB(bool Z, Reg Rn, Reg /*Rd*/) {
    return SignOrAuthenticate(*this, Z, Rn);
}

bool TranslatorVisitor::AUTIA_1(bool Z, Reg Rn, Reg /*Rd*/) {
    return SignOrAuthenticate(*this, Z, Rn);
}

bool TranslatorVisitor::AUTIB_1(bool Z, Reg Rn, Reg /*Rd*/) {
    return SignOrAuthenticate(*this, Z, Rn);
}

bool TranslatorVisitor::AUTDA(bool Z, Reg Rn, Reg /*Rd*/) {
    return SignOrAuthenticate(*this, Z, Rn);
}

bool TranslatorVisitor::AUTDB(bool Z, Reg Rn, Reg /*Rd*/) {
    return SignOrAuthenticate(*this, Z, Rn);
}

// No instruction adds an authentication code to a pointer, so there is none to remove.
bool TranslatorVisitor::XPAC_1(bool /*D*/, Reg /*Rd*/) {
    return true;
}

// PACGA computes a 32-bit code from a value and a modifier with a key that the program cannot
// read, and the program can only compare one such code with another. Any function of the two
// inputs therefore serves. This one multiplies and shifts twice, and is not the
// architecture's QARMA cipher.
bool TranslatorVisitor::PACGA(Reg Rm, Reg Rn, Reg Rd) {
    const IR::U64 value = X(64, Rn);
    const IR::U64 modifier = Rm == Reg::SP ? IR::U64(SP(64)) : IR::U64(X(64, Rm));

    IR::U64 code = ir.Mul(ir.Eor(value, ir.RotateRight(modifier, ir.Imm8(29))), ir.Imm64(0x9E3779B97F4A7C15));
    code = ir.Eor(code, ir.LogicalShiftRight(code, ir.Imm8(31)));
    code = ir.Mul(ir.Eor(code, modifier), ir.Imm64(0xBF58476D1CE4E5B9));

    X(64, Rd, ir.And(code, ir.Imm64(0xFFFFFFFF00000000)));
    return true;
}

bool TranslatorVisitor::BRA(bool Z, bool /*M*/, Reg Rn, Reg Rm) {
    if (!Z && Rm != Reg::R31) {
        return UnallocatedEncoding();
    }
    return BR(Rn);
}

bool TranslatorVisitor::BLRA(bool Z, bool /*M*/, Reg Rn, Reg Rm) {
    if (!Z && Rm != Reg::R31) {
        return UnallocatedEncoding();
    }
    return BLR(Rn);
}

bool TranslatorVisitor::RETA(bool /*M*/) {
    return RET(Reg::R30);
}

bool TranslatorVisitor::LDRA(bool /*M*/, bool S, Imm<9> imm9, bool W, Reg Rn, Reg Rt) {
    const bool wback = W;
    const u64 offset = concatenate(Imm<1>{S}, imm9).SignExtend<u64>() << 3;

    if (wback && Rn == Rt && Rn != Reg::R31) {
        return UnpredictableInstruction();
    }

    // TODO: Check SP alignment
    IR::U64 address = Rn == Reg::SP ? IR::U64(SP(64)) : IR::U64(X(64, Rn));
    address = ir.Add(address, ir.Imm64(offset));

    const auto data = Mem(address, 8, IR::AccType::NORMAL);
    X(64, Rt, ZeroExtend(data, 64));

    if (wback) {
        if (Rn == Reg::SP) {
            SP(64, address);
        } else {
            X(64, Rn, address);
        }
    }

    return true;
}

}  // namespace Dynarmic::A64
