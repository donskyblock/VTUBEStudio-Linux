# vtube.donsb.xyz

The website, served by the Cloudflare Worker `vtube-donsb-xyz-production`.

```sh
npm install
npx wrangler dev      # preview on localhost
npx wrangler deploy   # build and publish
```

- `pages/` has the front page and the shared layout, `content/` the docs in Markdown. The phone
  protocol page is built from `../docs/phone-protocol.md`.
- `static/` is copied as it is. `static/install.sh` is the installer: `/get` and `/install.sh` serve the
  copy on GitHub's `main` branch, and fall back to the deployed one if GitHub doesn't answer.
- `static/media/look/` is the avatar in 65 head positions, drawn by `vts-app --capture`.
- `npx wrangler rollback` goes back to the previous version.
