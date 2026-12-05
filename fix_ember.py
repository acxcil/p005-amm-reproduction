import ember.features as f
p = f.__file__
s = open(p, encoding="utf-8").read()
old = "transform([raw_obj['entry']])"
new = "transform([list(raw_obj['entry'])])"
if old in s:
    open(p, "w", encoding="utf-8").write(s.replace(old, new))
    print("patched", p)
else:
    print("already patched or text not found")