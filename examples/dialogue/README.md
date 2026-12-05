# Neutral dialogue example

`library/policies` contains self-authored synthetic facts. `library/profile.json` is outside the indexed directory and supplies optional branch clarification only for opening-time questions. Borrowing questions require no branch. It uses the same generic dialogue core tested with neutral instruments/software and the separate local laptop demonstration.

Import the policies directory, start the existing API with your local model and `--dialogue-profile examples/dialogue/library/profile.json`, and ask “借阅期限多久？” or “开放时间是什么？”. After the latter, reply “东馆”, then “不对，是西馆”. Clear/end tasks with the standard task API or the local frontend. See docs/release/DIALOGUE.md for the schema and limitations. This is a bounded authored functional fixture, not a business accuracy dataset.
