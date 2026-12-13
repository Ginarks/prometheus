import sys
sys.path.insert(0, '/home/ginarks/.gintools')
import gintools.web as web
import socks, socket, ssl, urllib.parse, re

params = urllib.parse.urlencode({"q": "rust 1.0 release", "kl": "wt-wt"})
s = socks.socksocket(socket.AF_INET, socket.SOCK_STREAM)
s.setproxy(socks.PROXY_TYPE_SOCKS5, "127.0.0.1", 9050, rdns=True)
s.connect(("html.duckduckgo.com", 443))
ctx = ssl.create_default_context()
ts = ctx.wrap_socket(s, server_hostname="html.duckduckgo.com")
crlf = "\r\n"
hdr = (
    "Host: html.duckduckgo.com" + crlf +
    "User-Agent: " + web.TOR_UA + crlf +
    "Accept: text/html" + crlf +
    "Accept-Language: en-US,en;q=0.9" + crlf +
    "Connection: close" + crlf + crlf
)
req = "GET /html/?" + params + " HTTP/1.1" + crlf + hdr + crlf
ts.sendall(req.encode())
resp = b""
while True:
    chunk = ts.recv(65536)
    if not chunk:
        break
    resp += chunk
ts.close()
raw = resp.decode("utf-8", errors="replace")
sep = raw.find("\r\n\r\n")
headers = raw[:sep] if sep >= 0 else ""
body = raw[sep + 4:] if sep >= 0 else raw

# dechunk properly
def dechunk(b):
    out = []
    while b:
        idx = b.find("\r\n")
        if idx < 0:
            break
        try:
            size = int(b[:idx].split(";", 1)[0], 16)
        except ValueError:
            break
        if size == 0:
            break
        out.append(b[idx + 2:idx + 2 + size])
        b = b[idx + 2 + size:]
        if b.startswith("\r\n"):
            b = b[2:]
    return "".join(out)

html = dechunk(body)
print("DECHUNKED LEN:", len(html))
print("has result__a:", "result__a" in html)
print("has result__snippet:", "result__snippet" in html)

# count chunks in raw body
import re as _re
chunk_sizes = _re.findall(r"(?m)^([0-9a-f]+)\r\n", body)
print("chunk markers found:", len(chunk_sizes))
print("last 300 chars of body:", body[-300:])

idx = html.find("result__a")
if idx >= 0:
    print("--- around result__a ---")
    print(html[max(0,idx-300):idx+800])
else:
    print("--- no result__a, showing 3000 chars ---")
    print(html[:3000])