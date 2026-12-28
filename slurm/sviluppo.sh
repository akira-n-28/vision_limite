# Trap di uscita comune. Solo un indice completo libera la dipendenza.
sviluppo_esito() {
  local code=$? digest termine=1024
  if [[ ${SLURM_JOB_NAME:-} == mv-cp-* ]]; then termine=8192; fi
  if [[ ${SLURM_JOB_NAME:-} == mv-sol-* ]]; then termine=soluzione-8192; fi
  if [[ ${SLURM_JOB_NAME:-} == mv-mat-estendi || ${SLURM_JOB_NAME:-} == mv-mat-controllo ]]; then termine=matrice-completamento; fi
  if [[ ${SLURM_JOB_NAME:-} == mv-mt-* ]]; then termine=matrice-training; fi
  if [[ ${SLURM_JOB_NAME:-} == mv-bat-* ]]; then termine=matrice-batteria; fi
  if [[ $code == 0 && -f $out/indice.json ]]; then
    digest=$(sha256sum "$out/indice.json") || exit 1
    ledger_note ok "sviluppo $termine $sha indice ${digest%% *} (uscita 0)" || exit 1
    exit 0
  fi
  if [[ $code == 0 ]]; then code=1; fi
  ledger_note failed "sviluppo $termine $sha $out (uscita $code)"
  exit "$code"
}
