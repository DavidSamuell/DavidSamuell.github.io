import { getCollection } from 'astro:content';
import { PUBLICATIONS } from '../data/publications';
import { PROJECTS } from '../data/projects';
import { SKILL_GROUPS } from '../data/skills';

export async function GET() {
  const articles = await getCollection('articles', ({ data }) => !data.draft);

  const entries = [
    ...articles.map((a) => ({
      title: a.data.title,
      description: a.data.description,
      url: `/blog/${a.id}/`,
      kind: 'Article',
      tags: a.data.tags,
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
      url: p.deepDiveUrl ?? '/projects/',
      kind: 'Project',
      tags: p.tags,
    })),
    {
      title: 'Experience, Education & Technical Skills',
      description:
        'Lead AI Engineer at Bookbot, Research Assistant at The University of Melbourne, AI Engineer Intern at FOTOYU, plus full technical skills.',
      url: '/experience/',
      kind: 'Experience',
      tags: SKILL_GROUPS.flatMap((g) => g.items),
    },
  ];

  return new Response(JSON.stringify(entries), {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
}
