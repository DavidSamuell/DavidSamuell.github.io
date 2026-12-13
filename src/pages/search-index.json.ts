import { getCollection } from 'astro:content';
import { PUBLICATIONS } from '../data/publications';
import { PROJECTS } from '../data/projects';

export async function GET() {
  const articles = await getCollection('articles', ({ data }) => !data.draft);
  const notes = await getCollection('notes', ({ data }) => !data.draft);

  const entries = [
    ...articles.map((a) => ({
      title: a.data.title,
      description: a.data.description,
      url: `/blog/${a.id}/`,
      kind: 'Article',
      tags: a.data.tags,
    })),
    ...notes.map((n) => ({
      title: n.data.title,
      description: n.data.description,
      url: `/notes/${n.id}/`,
      kind: 'Note',
      tags: n.data.tags,
    })),
    ...PUBLICATIONS.map((p) => ({
      title: p.title,
      description: `${p.venue} — ${p.summary}`,
      url: `/research/#${p.id}`,
      kind: 'Paper',
      tags: [p.venue, String(p.year)],
    })),
    ...PROJECTS.map((p) => ({
      title: `${p.name} — ${p.tagline}`,
      description: p.description,
      url: '/projects/',
      kind: 'Project',
      tags: p.tags,
    })),
  ];

  return new Response(JSON.stringify(entries), {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
}
