# David Samuel — Personal Website

Personal website and research writing built with [Astro](https://astro.build/), styled from the extracted taste canvas in `taste/sebastianraschka/`.

## Local development

```bash
npm install
npm run dev
```

Build and type-check:

```bash
npm run build
npm run preview
```

## Content

- **Articles:** `src/content/articles/*.md`
- **Quick Notes:** `src/content/notes/*.md`
- **Publications:** `src/data/publications.ts`
- **Projects:** `src/data/projects.ts`
- **Site metadata:** `src/data/site.ts`

## Deployment

Pushes to `main` build and deploy automatically to GitHub Pages via `.github/workflows/deploy.yml`. Make sure repository **Settings → Pages → Build and deployment → Source** is set to **GitHub Actions**.
