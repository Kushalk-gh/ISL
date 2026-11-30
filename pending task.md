# ISL Text-to-Skeleton — Pending Tasks and Submission Readiness

**Last updated:** 27 November 2026

Bro, let's keep the focus on completing the existing ISL-Text-to-Skeleton project. The objective is documentation, verification, bug fixing, backup checks and GitHub submission readiness.

Do not expand the project with new features. Work only on completing, verifying and documenting the existing implementation.

## 1. Current project status

The project has made substantial progress, but it is not yet fully verified or submission-ready.

### Completed work

- Git backup and bundle verification from an earlier audit.
- Curated dataset evidence preparation.
- `.gitignore` updates to exclude private data, videos, archives and unnecessary files.
- `START_HERE.md` created.
- `PROJECT_TREE.txt` created.
- GitHub audit branch created and pushed.
- 11 curated dataset evidence files uploaded.
- Project title finalized.
- Expanded `README.md` with project overview, objectives, features, architecture, technologies, setup, execution, testing guidance, dataset requirements and limitations.
- README formatting checked using `git diff --check`; no whitespace errors remained after correcting the final newline.

**Latest previously documented GitHub commit:**
`5ffb861be795153870a7c1cb69e8a6108c6ed0c9`

**Current audit branch:**

`audit/project-docs-dataset-2026-11-27`

The README update is currently a local modification and must be included in the next documentation commit after final review.

## 2. Pending documentation tasks

### Completed

| Task | Status |
|---|---|
| Expand `README.md` | Completed |
| README formatting verification | Completed |
| Create `START_HERE.md` | Completed |
| Create `PROJECT_TREE.txt` | Completed |

### Still pending

| Priority | Task | Required work |
|---|---|---|
| High | `START_HERE.md` | Add Windows PowerShell setup instructions alongside Ubuntu instructions. Verify the existing commands and correct the stale clone-branch instruction. |
| High | Dependency verification | Verify actual imports and installed dependencies inside the project virtual environment, especially MediaPipe. Compare with `requirements.txt`. |
| Medium | `KK_DIRECTORY_TREE.txt` | Complete the planned secondary directory inventory if still required. |
| Medium | Test documentation | Record actual test cases, execution commands, results and skipped tests. |
| Medium | Project limitations | Keep limitations consistent across README and other documentation. |
| Medium | Empty test file | Inspect `tests/test_dataset_health_scanner.py`; decide whether to implement it or remove it after review. |

### Dependency verification note

The latest package check used `/usr/bin/python3` (Python 3.12.3), with `VIRTUAL_ENV` empty. It did not inspect the active `.venv-isl` environment. Therefore, missing packages reported by that check must not be treated as proof that the project environment lacks those packages.

The active SQLite database, `database/isl_catalog.db`, was confirmed as tracked by Git.

## 3. Pending technical verification

Documentation must describe actual application behaviour, not assumed functionality.

| Task | Required verification |
|---|---|
| Text processing | Confirm text input is converted into the intended gloss sequence. |
| Sign-video retrieval | Verify matching clips are retrieved from the available vocabulary. |
| Video preprocessing | Check frame extraction and video handling. |
| Body pose estimation | Validate RTMLib/RTMPose outputs. |
| Hand landmark detection | Revisit the unresolved hand-landmark accuracy concerns. |
| Skeleton generation | Verify extracted landmarks produce the expected skeleton visualization. |
| Streamlit interface | Verify the complete application workflow. |
| Database | Check vocabulary records and database consistency. |

**Important:** Do not claim perfect hand tracking, complete ISL translation or publish accuracy figures without actual measurements.

## 4. Pending backup and GitHub tasks

| Task | Status |
|---|---|
| Local Git backup | Previously verified |
| GitHub audit branch | Previously pushed |
| Curated dataset evidence | Uploaded |
| Google Drive complete backup | Completion not confirmed |
| Git bundle/archive contents | Needs final contents verification |
| Merge audit branch into intended submission branch | Not yet decided |
| Final Git working-tree review | Pending |
| Updated README and pending-task file Git commit | Pending |
| Push updated documentation commit | Pending |

Preserve the existing backup branch. Avoid unnecessary force-pushes.

The audit branch has not been merged into `main`. The previous live GitHub fetch attempt timed out, so cached remote-tracking information must not be treated as fresh confirmation of GitHub state.

## 5. Final end-to-end testing

This is one of the most important remaining tasks.

Run the application from a properly configured environment and record actual results.

### Final validation checklist

**0 of 12 verified**

- [ ] Application starts successfully.
- [ ] Text input is accepted.
- [ ] Gloss sequence is generated correctly.
- [ ] Corresponding sign-video clips are retrieved.
- [ ] Video frames are processed correctly.
- [ ] RTMPose body landmarks are detected.
- [ ] MediaPipe hand landmarks are detected.
- [ ] Skeleton visualization is generated.
- [ ] Output is displayed correctly in Streamlit.
- [ ] Vocabulary review utility works.
- [ ] Database operations work correctly.
- [ ] No critical runtime errors remain.

This is a working checklist, not a record of completed tests. Tick items only after verifying them.

## 6. Test-file review

The following test files are relevant to the current project audit:

- `tests/test_intelligent_source_selector.py`
- `tests/test_sign_mapper.py`
- `tests/test_dataset_health_scanner.py`

The scanner test file was previously found to be empty and untracked. It must be inspected before deciding whether to implement or remove it. Do not describe it as a functioning test until verified.

The README currently documents the available test areas and the command:

```bash
python -m pytest tests -q
```

Actual test results still need to be recorded from the configured project environment.

## 7. Dataset and resource verification

- Confirm the active SQLite catalogue is available.
- Confirm required sign-video resources are available outside GitHub.
- Verify the tracked hand-landmarker model file.
- Check dataset metadata and curated evidence.
- Verify Google Drive integration only when the required configuration and credentials are available.
- Do not commit credentials, tokens, raw videos or unnecessary backup archives.

## 8. Recommended documentation structure

```text
ISL-Text-to-Skeleton/
│
├── README.md
├── START_HERE.md
├── PROJECT_TREE.txt
├── KK_DIRECTORY_TREE.txt
├── pending task.md
├── requirements.txt
├── .gitignore
│
├── app.py
├── database/
│   ├── schema.sql
│   └── isl_catalog.db
│
├── models/
│   └── hand_landmarker.task
│
├── tools/
│   └── isl_vocabulary_review.py
│
├── tests/
│   └── ...
│
├── docs/
│   └── ...
│
└── dataset/
    └── curated evidence
```

This is a target documentation view, not a claim that every listed file or directory has been verified in its current location.

## 9. Recommended order of completion

Follow this order to avoid repeatedly revisiting the same files.

1. **README.md** — completed.
2. **pending task.md** — update and include in the documentation commit.
3. **START_HERE.md** — add Windows PowerShell instructions and verify Ubuntu setup.
4. **Directory documentation** — finish `PROJECT_TREE.txt` and `KK_DIRECTORY_TREE.txt` as required.
5. **Dependency verification** — inspect the actual project virtual environment.
6. **Application verification** — run the complete text-to-skeleton pipeline and investigate remaining issues.
7. **Test review** — run tests, record results and resolve the empty scanner test file.
8. **Backup verification** — confirm Google Drive contents and Git bundle.
9. **Final GitHub audit** — review the branch, working tree and remote synchronization; decide on merging.
10. **Submission readiness** — complete the final documentation, dependency, execution and verification review.

## 10. Immediate Git task

The next documentation update should include only:

- `README.md`
- `pending task.md`

Before committing:

- Review the complete diff.
- Confirm both files are included.
- Confirm no unrelated files are staged.
- Preserve `tests/test_dataset_health_scanner.py` until its separate review.
- Confirm the current branch and remote status.

Do not stage, commit or push unrelated files.

## Final objective

Bro, don't add new features now. Our objective is to make the existing implementation stable, verifiable, properly documented and easy for another person to run.

Complete each task only after checking the actual project. Keep the documentation honest about limitations and distinguish completed work from pending verification.