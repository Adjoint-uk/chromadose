# chromadose home page

The landing page for chromadose, served at **https://chromadose.adjoint.uk**,
with the mkdocs documentation under **/docs/**.

`index.html` is a single self-contained static file (all CSS and JS inline, no
build step, no external requests). Edit it directly. The docs source stays in
`chromadose/docs` and `chromadose/mkdocs.yml`.

## Addresses

| Address | What |
|---|---|
| chromadose.adjoint.uk | this home page (Cloudflare Pages project `chromadose`) |
| chromadose.adjoint.uk/docs/ | mkdocs documentation, built by the workflow |
| chromadose-app.adjoint.uk | the web app (`web/`), served from our server through a Cloudflare tunnel |

## Hosting: Cloudflare Pages

`.github/workflows/site.yml` builds the docs into `docs/`, adds `site/` (minus
this README) and uploads the result to the Pages project `chromadose` (a
Direct Upload project, not Git-connected). It runs on pushes to `main` that
touch `site/` or the docs, and by hand from the Actions tab
(**Website → Run workflow**). It needs two repository secrets:
`CLOUDFLARE_API_TOKEN` (*Cloudflare Pages: Edit* only) and
`CLOUDFLARE_ACCOUNT_ID`.

`_headers` sets a strict CSP for the home page and a looser one under `/docs/`
(the docs load MathJax from unpkg).

This replaces the GitHub Pages docs site (`adjoint-uk.github.io/chromadose`).
It follows the same pattern as cross-control and llm-secrets: one product,
one `<product>.adjoint.uk` home page, one `site/` folder.
