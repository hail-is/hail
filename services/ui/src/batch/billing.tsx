import { createRoot } from 'react-dom/client';
import { BillingProjectsPage } from './billing/BillingProjectsPage';
import { BillingProjectPage } from './billing/BillingProjectPage';
import { BillingPage } from './billing/BillingPage';
import { QuotesPage } from './billing/QuotesPage';
import { QuotePage } from './billing/QuotePage';

const handlers: Record<string, (el: HTMLElement) => void> = {
  'billing-root': (el) => {
    const basePath = el.dataset.basePath ?? '';
    const isGlobalBm = el.dataset.isGlobalBm === 'true';
    const username = el.dataset.username ?? '';
    const params = new URLSearchParams(window.location.search);
    const initialStart = params.get('start') ?? '';
    const initialEnd = params.get('end') ?? '';
    createRoot(el).render(
      <BillingPage basePath={basePath} isGlobalBm={isGlobalBm} username={username} initialStart={initialStart} initialEnd={initialEnd} />
    );
  },
  'billing-projects-root': (el) => {
    const basePath = el.dataset.basePath ?? '';
    const canCreateBp = el.dataset.canCreateBp === 'true';
    const canCreateQuotes = el.dataset.canCreateQuotes === 'true';
    createRoot(el).render(
      <BillingProjectsPage
        basePath={basePath}
        canCreateBp={canCreateBp}
        canCreateQuotes={canCreateQuotes}
      />
    );
  },
  'billing-project-root': (el) => {
    const basePath = el.dataset.basePath ?? '';
    const bpName = el.dataset.bpName ?? '';
    const username = el.dataset.username ?? '';
    createRoot(el).render(
      <BillingProjectPage basePath={basePath} bpName={bpName} username={username} />
    );
  },
  'quotes-root': (el) => {
    const basePath = el.dataset.basePath ?? '';
    const canCreate = el.dataset.canCreate === 'true';
    createRoot(el).render(<QuotesPage basePath={basePath} canCreate={canCreate} />);
  },
  'quote-root': (el) => {
    const basePath = el.dataset.basePath ?? '';
    const quoteName = el.dataset.quoteName ?? '';
    createRoot(el).render(
      <QuotePage basePath={basePath} quoteName={quoteName} />
    );
  },
};

for (const [id, mount] of Object.entries(handlers)) {
  const el = document.getElementById(id);
  if (el) {
    mount(el);
    break;
  }
}
