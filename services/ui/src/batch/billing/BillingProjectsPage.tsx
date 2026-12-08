import { useState, useEffect, useCallback, useRef } from 'react';
import type { BillingProject } from '../../shared/batchApi';
import { createHailApi } from '../../shared/batchApi';
import { userFacingErrorMessage } from '../../shared/hailApiFetch';
import { ErrorBanner, BillingProjectsTable, CreateBpModal } from './shared';

interface Props {
  basePath: string;
  isGlobalBm: boolean;
  canCreateBp: boolean;
  canCreateQuotes: boolean;
}


export function BillingProjectsPage({ basePath, isGlobalBm, canCreateBp, canCreateQuotes }: Props) {
  const api = useRef(createHailApi(basePath)).current;
  const [bps, setBps] = useState<BillingProject[] | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [showCreate, setShowCreate] = useState(false);

  const fetchData = useCallback(async () => {
    try {
      const data = await api.getBillingProjects();
      setBps(data);
      setError(null);
    } catch (e) {
      setError(userFacingErrorMessage(e));
    } finally {
      setLoading(false);
    }
  }, [api]);

  useEffect(() => { void fetchData(); }, [fetchData]);

  // Projects created by the batch test suite (see batch/test/billing_projects.py).
  const isTestBp = (bp: BillingProject) => bp.billing_project.startsWith('__testproject_');
  const realBps = bps?.filter((bp) => !isTestBp(bp)) ?? [];
  const testBps = bps?.filter(isTestBp) ?? [];
  const openBps = realBps.filter((bp) => bp.status === 'open');
  const closedBps = realBps.filter((bp) => bp.status === 'closed');

  return (
    <div>
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-2 text-2xl font-light">
          <span className="text-slate-400">Billing</span>
          <span className="text-slate-300">›</span>
          <span>Billing Projects</span>
        </div>
        <div className="flex items-center gap-3">
          {canCreateBp && (
            <button
              onClick={() => { setShowCreate(true); }}
              className="bg-blue-600 text-white px-4 py-2 rounded text-sm hover:bg-blue-700"
            >
              New Billing Project
            </button>
          )}
        </div>
      </div>

      {error && <ErrorBanner message={error} />}

      {loading && (
        <div className="flex items-center justify-center mt-12">
          <span className="text-3xl font-light text-sky-600">Loading&hellip;</span>
        </div>
      )}

      {!loading && !error && (
        <>
          <BillingProjectsTable
            label="Open Billing Projects"
            bps={openBps}
            basePath={basePath}
            emptyMessage="No open billing projects found."
            showQuote
          />
          <BillingProjectsTable
            label="Closed Billing Projects"
            bps={closedBps}
            basePath={basePath}
            emptyMessage="No closed billing projects."
            defaultOpen={false}
            showQuote
          />
          {testBps.length > 0 && (
            <BillingProjectsTable
              label="Test Billing Projects"
              bps={testBps}
              basePath={basePath}
              emptyMessage="No test billing projects."
              defaultOpen={false}
              showQuote
            />
          )}
        </>
      )}

      {showCreate && (
        <CreateBpModal
          basePath={basePath}
          onClose={() => { setShowCreate(false); }}
          onCreated={() => void fetchData()}
        />
      )}
    </div>
  );
}
