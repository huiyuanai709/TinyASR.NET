#!/usr/bin/env bash
# Confirm a Native AOT x64 binary was compiled for the requested instruction set.
# Usage: check-aot-isa.sh <binary> <avx2|avx512>
#
# Only the managed-code section is inspected. The Native AOT runtime in .text
# ships AVX-512 implementations that dispatch on CPUID at run time, so an avx2
# build still contains zmm instructions outside the managed code.
# avx2:   managed code uses ymm and has no zmm.
# avx512: managed code uses zmm.
#
# Disassembly uses objdump -d -j <section>. Linux: __managedcode. Windows PE: .managed.
# When no managed-code section is found (Windows PE keeps it in .text), the
# check falls back to the whole binary and looks for floating-point zmm ops.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: check-aot-isa.sh <binary> <avx2|avx512>" >&2
  exit 2
fi

binary="$1"
isa="$2"
if [ ! -f "$binary" ]; then
  echo "missing binary: ${binary}" >&2
  exit 1
fi
case "$isa" in
  avx2|avx512) ;;
  *) echo "isa must be avx2 or avx512" >&2; exit 2 ;;
esac

find_dumpbin() {
  local vswhere candidate install latest dump
  for candidate in \
    "/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe" \
    "/mnt/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe"
  do
    if [ -f "$candidate" ]; then vswhere="$candidate"; break; fi
  done
  [ -n "${vswhere:-}" ] || return 1
  install="$("$vswhere" -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | tr -d '\r')"
  [ -n "$install" ] || return 1
  if command -v cygpath >/dev/null 2>&1; then install="$(cygpath -u "$install")"; fi
  latest="$(find "$install/VC/Tools/MSVC" -maxdepth 1 -mindepth 1 -type d 2>/dev/null | sort | tail -n 1)"
  dump="${latest}/bin/Hostx64/x64/dumpbin.exe"
  [ -f "$dump" ] || return 1
  printf '%s\n' "$dump"
}

tool=""
if command -v objdump >/dev/null 2>&1 && objdump -f "$binary" >/dev/null 2>&1; then
  tool=objdump
elif command -v llvm-objdump >/dev/null 2>&1 && llvm-objdump --version >/dev/null 2>&1; then
  tool=llvm-objdump
elif [ "$(uname -s)" = "Darwin" ] && xcrun --find llvm-objdump >/dev/null 2>&1; then
  tool="xcrun llvm-objdump"
elif dumpbin="$(find_dumpbin)"; then
  tool="dumpbin"
fi
if [ -z "$tool" ]; then
  echo "need objdump, llvm-objdump, or dumpbin to check ${binary}" >&2
  exit 1
fi

disasm_section() {
  local section="$1"
  case "$tool" in
    objdump) objdump -d -j "$section" --no-show-raw-insn "$binary" 2>/dev/null || true ;;
    llvm-objdump) llvm-objdump -d --section="$section" "$binary" 2>/dev/null || true ;;
    "xcrun llvm-objdump") xcrun llvm-objdump -d --section="$section" "$binary" 2>/dev/null || true ;;
    dumpbin) "$dumpbin" /DISASM /NOLOGO "/SECTION:$section" "$binary" 2>/dev/null | tr -d '\r' || true ;;
  esac
}

disasm_all() {
  case "$tool" in
    objdump) objdump -d --no-show-raw-insn "$binary" ;;
    llvm-objdump) llvm-objdump -d "$binary" ;;
    "xcrun llvm-objdump") xcrun llvm-objdump -d "$binary" ;;
    dumpbin) "$dumpbin" /DISASM /NOLOGO "$binary" | tr -d '\r' ;;
  esac
}

count() { grep -ci -- "$1" || true; }

scope=""
listing=""
for section in __managedcode .managed; do
  listing="$(disasm_section "$section")"
  # A missing section yields a header but no instructions.
  if [ "$(printf '%s\n' "$listing" | grep -cE '^[[:space:]]*[0-9a-fA-F]+[:[:space:]]' || true)" -gt 100 ]; then
    scope="$section"
    break
  fi
  listing=""
done
if [ -z "$scope" ]; then
  listing="$(disasm_all)"
  scope="whole-binary"
fi

ymm="$(printf '%s\n' "$listing" | count ymm)"
zmm="$(printf '%s\n' "$listing" | count zmm)"
fma="$(printf '%s\n' "$listing" | count vfmadd)"
echo "isa-check ${isa}: scope=${scope} tool=${tool} ymm=${ymm} zmm=${zmm} vfmadd=${fma} binary=${binary}"

if [ "$scope" = "whole-binary" ]; then
  # No separate managed-code section (Windows PE keeps it in .text). The runtime's
  # own AVX-512 code is integer-only, so floating-point zmm instructions
  # (vaddps, vmulps, vfmadd*ps, ... on zmm) only come from AVX-512 managed code.
  zmmfp="$(printf '%s\n' "$listing" | grep -i zmm | grep -cE 'p[sd][[:space:]]' || true)"
  echo "isa-check ${isa}: whole-binary float zmm=${zmmfp}"
  case "$isa" in
    avx2)
      if [ "$ymm" -lt 100 ] || [ "$zmmfp" -ne 0 ]; then
        echo "avx2 check failed (whole binary): expected ymm and no float zmm" >&2; exit 1
      fi ;;
    avx512)
      if [ "$zmmfp" -lt 50 ]; then
        echo "avx512 check failed (whole binary): no float zmm instructions" >&2; exit 1
      fi ;;
  esac
else
  case "$isa" in
    avx2)
      if [ "$ymm" -lt 100 ] || [ "$fma" -lt 1 ] || [ "$zmm" -ne 0 ]; then
        echo "avx2 check failed: managed code is missing ymm/vfmadd or contains zmm" >&2; exit 1
      fi ;;
    avx512)
      if [ "$zmm" -lt 100 ]; then
        echo "avx512 check failed: managed code does not contain zmm" >&2; exit 1
      fi ;;
  esac
fi
