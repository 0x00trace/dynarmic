/* This file is part of the dynarmic project.
 * Copyright (c) 2026 0x00trace
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

// The atomic instructions of FEAT_LSE: compare and swap (CAS, CASP), and the atomic memory
// operations (LDADD, LDCLR, LDEOR, LDSET, LDSMAX, LDSMIN, LDUMAX, LDUMIN, SWP).
//
// Each is translated as an exclusive load, the operation, and an exclusive store of the result.
// The exclusive store succeeds only if memory still holds the loaded value, so the three
// together are atomic. If the store fails, because another core wrote the location in between,
// the block ends and the instruction runs again. Nothing else that the instruction changes may
// then have changed: a register that receives the old value keeps its own value until the
// store has succeeded.
//
// The acquire and release variants need no extra work on a host with a total store order, and
// on other hosts the exclusive accesses are ordered already.

namespace {

enum class AtomicOp {
    Add,
    Clr,
    Eor,
    Set,
    SMax,
    SMin,
    UMax,
    UMin,
    Swp,
};

constexpr auto acctype = IR::AccType::ATOMIC;

IR::U64 Address(TranslatorVisitor& v, Reg Rn) {
    // TODO: Check SP alignment
    return Rn == Reg::SP ? IR::U64(v.SP(64)) : IR::U64(v.X(64, Rn));
}

// a where mask is all ones, b where mask is zero.
IR::U64 Select(TranslatorVisitor& v, const IR::U64& mask, const IR::U64& a, const IR::U64& b) {
    return v.ir.Or(v.ir.And(a, mask), v.ir.AndNot(b, mask));
}

// All ones if value is zero, and zero if it is not.
IR::U64 MaskIfZero(TranslatorVisitor& v, const IR::U64& value) {
    const IR::U64 negated = v.ir.Sub(v.ir.Imm64(0), value);
    const IR::U64 nonzero = v.ir.LogicalShiftRight(IR::U64(v.ir.Or(value, negated)), v.ir.Imm8(63));
    return v.ir.Sub(nonzero, v.ir.Imm64(1));
}

// All ones if an exclusive store succeeded (status 0), and zero if it failed (status 1).
IR::U64 MaskIfStored(TranslatorVisitor& v, const IR::U32& status) {
    return v.ir.Sub(v.ir.ZeroExtendWordToLong(status), v.ir.Imm64(1));
}

// Writes value to the register if the exclusive store succeeded, and leaves the register as it
// is if not. The whole register is written, so a register that holds the address or an operand
// is intact when the instruction runs again.
void SetIfStored(TranslatorVisitor& v, const IR::U32& status, Reg reg, const IR::U64& value) {
    v.X(64, reg, Select(v, MaskIfStored(v, status), value, v.X(64, reg)));
}

// Ends the block. Execution goes on after the instruction if the exclusive store succeeded, and
// runs the instruction again if it failed.
bool EndWithRetry(TranslatorVisitor& v, const IR::U32& status) {
    v.ir.SetCheckBit(v.ir.IsZero(status));
    const auto stored = IR::Term::LinkBlock{v.ir.current_location->AdvancePC(4)};
    const auto again = IR::Term::LinkBlock{*v.ir.current_location};
    v.ir.SetTerm(IR::Term::CheckBit{stored, again});
    return false;
}

bool AtomicMemoryOperation(TranslatorVisitor& v, AtomicOp op, size_t size, Reg Rs, Reg Rn, Reg Rt) {
    const size_t datasize = 8 << size;
    const size_t dbytes = datasize / 8;

    const IR::U64 address = Address(v, Rn);
    const IR::UAny operand = v.X(datasize, Rs);
    const IR::UAny loaded = v.ExclusiveMem(address, dbytes, acctype);
    const IR::U64 old = v.ir.ZeroExtendToLong(loaded);

    IR::U64 result;
    switch (op) {
    case AtomicOp::Add:
        result = v.ir.Add(old, v.ir.ZeroExtendToLong(operand));
        break;
    case AtomicOp::Clr:
        result = v.ir.AndNot(old, v.ir.ZeroExtendToLong(operand));
        break;
    case AtomicOp::Eor:
        result = v.ir.Eor(old, v.ir.ZeroExtendToLong(operand));
        break;
    case AtomicOp::Set:
        result = v.ir.Or(old, v.ir.ZeroExtendToLong(operand));
        break;
    case AtomicOp::SMax:
        result = v.ir.MaxSigned(v.ir.SignExtendToLong(loaded), v.ir.SignExtendToLong(operand));
        break;
    case AtomicOp::SMin:
        result = v.ir.MinSigned(v.ir.SignExtendToLong(loaded), v.ir.SignExtendToLong(operand));
        break;
    case AtomicOp::UMax:
        result = v.ir.MaxUnsigned(old, v.ir.ZeroExtendToLong(operand));
        break;
    case AtomicOp::UMin:
        result = v.ir.MinUnsigned(old, v.ir.ZeroExtendToLong(operand));
        break;
    case AtomicOp::Swp:
        result = v.ir.ZeroExtendToLong(operand);
        break;
    }

    const IR::U32 status = v.ExclusiveMem(address, dbytes, acctype, v.ir.LeastSignificant(datasize, result));
    SetIfStored(v, status, Rt, old);
    return EndWithRetry(v, status);
}

// A compare and swap whose comparison fails stores the value it loaded. The store does not
// change memory, and it makes the comparison and the store one atomic step, as the
// architecture requires.
bool CompareAndSwap(TranslatorVisitor& v, size_t size, Reg Rs, Reg Rn, Reg Rt) {
    const size_t datasize = 8 << size;
    const size_t dbytes = datasize / 8;

    const IR::U64 address = Address(v, Rn);
    const IR::U64 compare = v.ir.ZeroExtendToLong(v.X(datasize, Rs));
    const IR::U64 replacement = v.ir.ZeroExtendToLong(v.X(datasize, Rt));
    const IR::U64 old = v.ir.ZeroExtendToLong(IR::UAny(v.ExclusiveMem(address, dbytes, acctype)));

    const IR::U64 equal = MaskIfZero(v, v.ir.Eor(old, compare));
    const IR::U64 data = Select(v, equal, replacement, old);

    const IR::U32 status = v.ExclusiveMem(address, dbytes, acctype, v.ir.LeastSignificant(datasize, data));
    SetIfStored(v, status, Rs, old);
    return EndWithRetry(v, status);
}

bool CompareAndSwapPair(TranslatorVisitor& v, bool sz, Reg Rs, Reg Rn, Reg Rt) {
    if (RegNumber(Rs) % 2 != 0 || RegNumber(Rt) % 2 != 0) {
        return v.UnallocatedEncoding();
    }
    const Reg Rs2 = Rs + 1;
    const Reg Rt2 = Rt + 1;

    const IR::U64 address = Address(v, Rn);

    if (!sz) {
        // Two words, the first at the lower address.
        const IR::U64 compare = v.ir.Pack2x32To1x64(IR::U32(v.X(32, Rs)), IR::U32(v.X(32, Rs2)));
        const IR::U64 replacement = v.ir.Pack2x32To1x64(IR::U32(v.X(32, Rt)), IR::U32(v.X(32, Rt2)));
        const IR::U64 old = IR::U64(v.ExclusiveMem(address, 8, acctype));

        const IR::U64 equal = MaskIfZero(v, v.ir.Eor(old, compare));
        const IR::U64 data = Select(v, equal, replacement, old);

        const IR::U32 status = v.ExclusiveMem(address, 8, acctype, data);
        SetIfStored(v, status, Rs, v.ir.ZeroExtendWordToLong(v.ir.LeastSignificantWord(old)));
        SetIfStored(v, status, Rs2, IR::U64(v.ir.LogicalShiftRight(old, v.ir.Imm8(32))));
        return EndWithRetry(v, status);
    }

    // Two doublewords.
    const IR::U128 loaded = IR::U128(v.ExclusiveMem(address, 16, acctype));
    const IR::U64 old_lo = v.ir.VectorGetElement(64, loaded, 0);
    const IR::U64 old_hi = v.ir.VectorGetElement(64, loaded, 1);

    const IR::U64 difference = v.ir.Or(v.ir.Eor(old_lo, v.X(64, Rs)), v.ir.Eor(old_hi, v.X(64, Rs2)));
    const IR::U64 equal = MaskIfZero(v, difference);
    const IR::U64 data_lo = Select(v, equal, v.X(64, Rt), old_lo);
    const IR::U64 data_hi = Select(v, equal, v.X(64, Rt2), old_hi);

    const IR::U32 status = v.ExclusiveMem(address, 16, acctype, v.ir.Pack2x64To1x128(data_lo, data_hi));
    SetIfStored(v, status, Rs, old_lo);
    SetIfStored(v, status, Rs2, old_hi);
    return EndWithRetry(v, status);
}

}  // namespace

bool TranslatorVisitor::CASB(bool /*L*/, Reg Rs, bool /*o0*/, Reg Rn, Reg Rt) {
    return CompareAndSwap(*this, 0, Rs, Rn, Rt);
}

bool TranslatorVisitor::CASH(bool /*L*/, Reg Rs, bool /*o0*/, Reg Rn, Reg Rt) {
    return CompareAndSwap(*this, 1, Rs, Rn, Rt);
}

bool TranslatorVisitor::CAS(bool sz, bool /*L*/, Reg Rs, bool /*o0*/, Reg Rn, Reg Rt) {
    return CompareAndSwap(*this, sz ? 3 : 2, Rs, Rn, Rt);
}

bool TranslatorVisitor::CASP(bool sz, bool /*L*/, Reg Rs, bool /*o0*/, Reg Rn, Reg Rt) {
    return CompareAndSwapPair(*this, sz, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDADDB(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::Add, 0, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDADDH(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::Add, 1, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDADD(bool sz, bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::Add, sz ? 3 : 2, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDCLRB(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::Clr, 0, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDCLRH(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::Clr, 1, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDCLR(bool sz, bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::Clr, sz ? 3 : 2, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDEORB(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::Eor, 0, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDEORH(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::Eor, 1, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDEOR(bool sz, bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::Eor, sz ? 3 : 2, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDSETB(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::Set, 0, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDSETH(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::Set, 1, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDSET(bool sz, bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::Set, sz ? 3 : 2, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDSMAXB(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::SMax, 0, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDSMAXH(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::SMax, 1, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDSMAX(bool sz, bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::SMax, sz ? 3 : 2, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDSMINB(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::SMin, 0, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDSMINH(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::SMin, 1, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDSMIN(bool sz, bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::SMin, sz ? 3 : 2, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDUMAXB(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::UMax, 0, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDUMAXH(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::UMax, 1, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDUMAX(bool sz, bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::UMax, sz ? 3 : 2, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDUMINB(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::UMin, 0, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDUMINH(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::UMin, 1, Rs, Rn, Rt);
}

bool TranslatorVisitor::LDUMIN(bool sz, bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::UMin, sz ? 3 : 2, Rs, Rn, Rt);
}

bool TranslatorVisitor::SWPB(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::Swp, 0, Rs, Rn, Rt);
}

bool TranslatorVisitor::SWPH(bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::Swp, 1, Rs, Rn, Rt);
}

bool TranslatorVisitor::SWP(bool sz, bool /*A*/, bool /*R*/, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, AtomicOp::Swp, sz ? 3 : 2, Rs, Rn, Rt);
}

}  // namespace Dynarmic::A64
