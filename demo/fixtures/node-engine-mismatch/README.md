# web-dashboard (ReproLens demo)

`package.json` requires Node `>=20` and `.nvmrc` pins 20, but the CI workflow
sets up Node 16. Vite 6 and `toSorted` need Node 20, so the CI build breaks.
