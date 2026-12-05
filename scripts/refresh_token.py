"""Write a new proxy token into .cache/colab.env: python3 scripts/refresh_token.py '<get_runtime JSON>'"""
import json, re, sys
d = json.loads(sys.argv[1]); ci = d["connectionInfo"]
p = ".cache/colab.env"; s = open(p).read()
s = re.sub(r"COLAB_TOKEN=.*", "COLAB_TOKEN=" + ci["token"], s); s = re.sub(r"COLAB_URL=.*", "COLAB_URL=" + ci["url"], s)
open(p, "w").write(s); print("token until", ci["expireTime"])
