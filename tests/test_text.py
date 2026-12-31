import sys; sys.path[:0] = ["train", "."]
from common import clean_text
import serve.runtime as r
for a, b in (("पर दोटे " * 9 + "पर", "पर दोटे"), ("हाँ हाँ ठीक है।", "हाँ हाँ ठीक है"), ("no no no wait", "no wait"), ("a b c a b c a b c d", "a b c d"), ("", ""),
             (None, ""), ("मुझे कल, जाना है.", "मुझे कल जाना है"), ("x y x y", "x y x y"), ("ek do teen", "ek do teen")):
    assert clean_text(a) == b == r.clean_text(a), (a, clean_text(a), r.clean_text(a))
print("text cleaning tests pass")
