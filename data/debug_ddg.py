import sys
sys.path.insert(0, '/home/ginarks/.gintools')
from gintools import web
import socks
import socket as _socket
import ssl
import os
import urllib.parse

proxy = os.environ.get('GINTOOLS_WEB_PROXY', 'socks5h://127.0.0.1:9050')
_s, _, addr = proxy.partition('://')
host, _, port = addr.partition(':')
port = int(port or 9050)

s = socks.socksocket(_socket.AF_INET, _socket.SOCK_STREAM)
s.setproxy(socks.PROXY_TYPE_SOCKS5, host, port, rdns=True)
s.connect(('html.duckduckgo.com', 443))
ctx = ssl.create_default_context()
ts = ctx.wrap_socket(s, server_hostname='html.duckduckgo.com')
req = 'GET /html/?' + urllib.parse.urlencode({'q': 'rust', 'kl': 'wt-wt'}) + ' HTTP/1.1\r\nHost: html.duckduckgo.com\r\nUser-Agent: ' + web.TOR_UA + '\r\nAccept: text/html\r\nConnection: close\r\n\r\n'
ts.sendall(req.encode())

resp = b''
while True:
    c = ts.recv(65536)
    if not c:
        break
    resp += c
ts.close()

raw = resp.decode('utf-8', 'replace')
sep = raw.find('\r\n\r\n')
print('HEADERS:')
print(raw[:sep])
print('---FIRST 150 OF BODY---')
print(raw[sep + 4:sep + 154])
print('---REAL FUNCTION---')
hits = web._ddg_search_tor('rust', max_results=5)
print('hits:', len(hits))
for h in hits[:3]:
    print(h)