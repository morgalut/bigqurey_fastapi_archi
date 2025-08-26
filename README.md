# what need add for fix and improve complete project 


| Source                | Can appear in results? | How?                                                 |
| --------------------- | ---------------------- | ---------------------------------------------------- |
| Database articles     | ✅ Yes                  | Always—returned by both Oracle SQL & Python fallback |
| History (API input)   | ❌ No                   | Only if also exists in DB (by `id`)                  |
| Current article (API) | ❌ No                   | Only if exists in DB                                 |
| Dummy “not found”     | ✅ Yes (if empty/low)   | Special case, no DB rows available                   |
