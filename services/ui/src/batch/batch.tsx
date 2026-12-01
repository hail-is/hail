import { createRoot } from 'react-dom/client';
import { BatchDetailsPage } from './components/BatchDetailsPage';
import { QueryProvider } from '../shared/queryClient';

const rootEl = document.getElementById('batch-details-root');
if (rootEl) {
  const basePath = rootEl.dataset.basePath ?? '';
  const batchId = rootEl.dataset.batchId ?? '';

  const root = createRoot(rootEl);
  root.render(
    <QueryProvider>
      <BatchDetailsPage
        basePath={basePath}
        batchId={batchId}
      />
    </QueryProvider>
  );
}
