# ISL Text-to-Skeleton — Pending Tasks and Submission Readiness

**Last updated:** 30 November 2026

The objective is to complete the existing ISL-Text-to-Skeleton academic project through documentation, verification, bug fixing, backup checks and GitHub submission readiness.

**Scope restriction:** Do not expand the project with new features. Focus only on completing, verifying, fixing and documenting the existing implementation.

## 1. Current project status

The documentation update has been committed and pushed successfully. However, the complete application workflow and final submission readiness have not yet been verified.

### Completed work

- Git backup and bundle verification from an earlier audit.
- Curated dataset evidence preparation.
- `.gitignore` updates to exclude private data, videos, archives and unnecessary files.
- `START_HERE.md` created and subsequently completely revised.
- `PROJECT_TREE.txt` created.
- GitHub audit branch created and pushed.
- 11 curated dataset evidence files uploaded.
- Project title finalized.
- Expanded `README.md` with project overview, objectives, features, architecture, technologies, setup, execution, testing guidance, dataset requirements and limitations.
- README formatting checked.
- `START_HERE.md` updated with Ubuntu/Linux and Windows PowerShell instructions.
- Startup instructions reviewed for Python 3.11, dependencies, application ports, database, dataset resources and troubleshooting.
- `pending task.md` added to the Git repository.
- All three documentation files passed staged whitespace checks.
- Documentation commit successfully pushed to the GitHub audit branch.
- Local and remote audit branch synchronization confirmed after the push.

### Latest confirmed GitHub commit

`cd52c4e`

**Commit message:**

`Complete project documentation and pending task tracker`

**Branch:**

`audit/project-docs-dataset-2026-11-27`

**Files committed:**
- `README.md`
- `START_HERE.md`
- `pending task.md`

**Commit summary:** 3 files changed, 875 insertions and 57 deletions.

The push completed successfully:

`5ffb861..cd52c4e`

The local branch and `origin/audit/project-docs-dataset-2026-11-27` were confirmed at `cd52c4e`.

### Current Git working-tree status

At the last check, the only untracked file was:

`tests/test_dataset_health_scanner.py`

It must remain untouched until its separate review.

## 2. Documentation tasks

### Completed

| Task | Status |
|---|---|
| Expand `README.md` | Completed |
| README formatting verification | Completed |
| Create and revise `START_HERE.md` | Completed |
| Add Ubuntu/Linux instructions | Completed |
| Add Windows PowerShell instructions | Completed |
| Correct startup guide clone-branch instructions | Completed |
| Create `PROJECT_TREE.txt` | Completed |
| Add `pending task.md` to Git | Completed |
| Commit and push documentation | Completed |

### Still pending

| Priority | Task | Required work |
|---|---|---|
| High | Dependency verification | Verify actual imports and installed dependencies inside the project virtual environment, especially MediaPipe. Compare with `requirements.txt`. |
| Medium | `KK_DIRECTORY_TREE.txt` | Complete the planned secondary directory inventory if still required. |
| Medium | Test documentation | Record actual test cases, execution commands, results and skipped tests. |
| Medium | Project limitations | Keep limitations consistent across README and other documentation. |
| Medium | Empty test file | Inspect `tests/test_dataset_health_scanner.py`; decide whether it should be implemented or removed after review. |

### Dependency verification note

The previous package check used `/usr/bin/python3` (Python 3.12.3), with `VIRTUAL_ENV` empty.

It did not verify the actual `.venv-isl` environment. Therefore, missing packages reported by that check must not be treated as proof that the project's virtual environment lacks those packages.

The active SQLite database, `database/isl_catalog.db`, was confirmed as tracked by Git.

MediaPipe is not declared in `requirements.txt`. Its compatible version and complete hand-processing workflow still require verification.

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
| GitHub audit branch | Push confirmed |
| Curated dataset evidence | Uploaded |
| Google Drive complete backup | Completion not confirmed |
| Git bundle/archive contents | Needs final contents verification |
| Audit branch synchronization | Confirmed at `cd52c4e` |
| Merge audit branch into intended submission branch | Not yet decided |
| Final Git working-tree review | Pending |
| Documentation commit and push | Completed |

### Backup branch warning

The backup branch is:

`backup/pre-hand-rendering-2026-11-13`

The last local tracking output reported this branch as 4 commits ahead and 4 commits behind its remote-tracking branch.

This relationship requires investigation before any synchronization.

- Preserve the backup branch.
- Do not reset or delete it.
- Do not force-push it.
- Do not merge it without reviewing the commit differences.
- Do not treat cached remote-tracking information as fresh remote confirmation.

The audit branch has not been merged into `main`.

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

The scanner test file was previously found to be empty and untracked.

It must be inspected before deciding whether to implement or remove it. Do not describe it as a functioning test until verified.

The README documents the test command:

```bash
python -m pytest tests -q
```

Actual test results still need to be recorded from the configured project environment.

Record:
- Total tests collected.
- Passed tests.
- Failed tests.
- Skipped tests.
- Any errors caused by missing optional resources or dependencies.

Do not count skipped tests as passed tests.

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

1. **Documentation submission** — README, START_HERE and pending task tracker committed and pushed. Completed.
2. **Update pending task tracker** — record this completed documentation submission. Current task.
3. **Directory documentation** — verify `PROJECT_TREE.txt` and complete `KK_DIRECTORY_TREE.txt` if required.
4. **Dependency verification** — inspect the actual project virtual environment and compare installed packages with `requirements.txt`.
5. **Application verification** — run the complete text-to-skeleton pipeline and investigate remaining issues.
6. **Test review** — run tests, record results and resolve the empty scanner test file.
7. **Dataset and resource verification** — check database, model, sign-video dataset and curated evidence.
8. **Backup verification** — confirm Google Drive contents and Git bundle.
9. **Final GitHub audit** — review the audit branch, backup branch, working tree and remote synchronization; decide on merging.
10. **Submission readiness** — complete the final documentation, dependency, execution and verification review.

## 10. Immediate Git task

The documentation commit has already been completed and pushed.

The next Git task is to update this tracker so it accurately records the completed documentation submission.

For that update:

- Review the complete diff.
- Stage only `pending task.md`.
- Do not stage `tests/test_dataset_health_scanner.py`.
- Confirm the current branch.
- Check staged whitespace.
- Commit and push the tracker update only after review.

Do not stage, commit or push unrelated files.

## Final objective

Bro, don't add new features now.

Our objective is to make the existing implementation stable, verifiable, properly documented and easy for another person to run.

Complete each task only after checking the actual project. Keep the documentation honest about limitations and distinguish completed work from pending verification.

The project should be described as submission-ready only after the required technical checks and final validation have actually been completed.
