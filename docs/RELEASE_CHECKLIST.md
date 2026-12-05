# Author release checklist (before public GitHub upload)

- [ ] Confirm author/institution approval and anonymization requirements for the journal review stage; remove historical path strings or personal identifiers if necessary, preserving original evidence privately and documenting any redaction.
- [ ] Confirm campus image/annotation and checkpoint distribution rights; decide whether to provide a controlled access procedure or an authorized public download. No raw data or model weights are supplied here.
- [ ] Confirm third-party licenses, dataset terms, and license for the authors' code and derived results. No `LICENSE` is fabricated. Add the agreed license, authors, affiliation/contact, citation metadata and manuscript identifier only after author approval.
- [ ] Verify all core assets in private storage with `scripts/check_assets.py` and record missing/mismatching files; use per-stage notebook gates for remaining assets.
- [ ] Keep private archives, `.pt`, `.odgt`, raw annotations, image-level traces, dataset images, private reviewer correspondence, and credentials out of Git. The `.gitignore` is defense in depth, not a privacy guarantee. Inspect `git status` and staged changes. Do not commit before review.
- [ ] Run `python scripts/verify_repo.py`, `python tests/smoke.py`, `python scripts/reproduce_r60.py --out reproduced_r60` and archive logs. If editing files after review, regenerate the repository manifest and version the candidate; original upstream artifacts should not be rewritten.
- [ ] Create a **private** repository first (e.g. `arht-fusion-reproducibility`). Upload contents, not the containing directory or ZIP. Publish only after permission and journal review policy are satisfied. If review is anonymous, use an approved anonymized access route.
- [ ] Verify repository from a clean clone; ensure README links work, no GitHub file-size limit exceeded, and authorized model/data links resolve. Record the commit SHA in the manuscript and response letter. A GitHub URL and release tag do not exist until the author creates them.

## Suggested Git commands (after review)

```bash
git init -b main
git add .
git status --short
git diff --cached --stat
git commit -m "R6.1 reproducibility release candidate"
# Replace with the actual private repository URL created by the author:
git remote add origin https://github.com/YOUR-ACCOUNT/arht-fusion-reproducibility.git
git push -u origin main
```

Do not use the placeholder URL literally. The author should authenticate with GitHub using their own secure workflow; do not include tokens or passwords in files or chat. After a successful clean clone and release review, create an immutable release/tag and cite the actual URL/commit. No remote repository has been created by preparing this package.
