# Trap di uscita comune. Solo un indice completo libera la dipendenza.
sviluppo_esito() {
  local code=$? digest
  if [[ $code == 0 && -f $out/indice.json ]]; then
    digest=$(sha256sum "$out/indice.json") || exit 1
    ledger_note ok "sviluppo 1024 $sha indice ${digest%% *} (uscita 0)" || exit 1
    exit 0
  fi
  if [[ $code == 0 ]]; then code=1; fi
  ledger_note failed "sviluppo 1024 $sha $out (uscita $code)"
  exit "$code"
}
