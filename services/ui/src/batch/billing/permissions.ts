export type BillingRole = 'global_bm' | 'quote_owner' | 'quote_manager' | 'bp_member';

export type Permission =
  | 'view_quote'
  | 'edit_quote'
  | 'edit_quote_amount'
  | 'close_quote'
  | 'add_manager'
  | 'manage_managers'
  | 'view_bp'
  | 'create_bp'
  | 'edit_bp_limit'
  | 'edit_bp_metadata'
  | 'add_bp_member'
  | 'manage_bp_members'
  | 'close_reopen_bp'
  | 'change_bp_quote'
  | 'view_events';

// Mirrors BILLING_ROLE_PERMISSIONS in batch/batch/billing_auth.py.
const ROLE_PERMISSIONS = new Map<BillingRole, Set<Permission>>([
  ['global_bm', new Set<Permission>([
    'view_quote', 'edit_quote', 'edit_quote_amount', 'close_quote', 'add_manager', 'manage_managers',
    'view_bp', 'create_bp', 'edit_bp_limit', 'edit_bp_metadata',
    'add_bp_member', 'manage_bp_members', 'close_reopen_bp', 'change_bp_quote', 'view_events',
  ])],
  ['quote_owner', new Set<Permission>([
    'view_quote', 'edit_quote', 'edit_quote_amount', 'close_quote', 'manage_managers',
    'view_bp', 'create_bp', 'edit_bp_limit', 'edit_bp_metadata',
    'close_reopen_bp', 'view_events',
  ])],
  ['quote_manager', new Set<Permission>([
    'view_quote', 'edit_quote',
    'view_bp', 'create_bp', 'edit_bp_limit', 'edit_bp_metadata',
    'close_reopen_bp', 'view_events',
  ])],
  ['bp_member', new Set<Permission>([
    'view_bp', 'edit_bp_metadata', 'view_events',
  ])],
]);

export function can(role: BillingRole | null | undefined, permission: Permission): boolean {
  if (!role) return false;
  return ROLE_PERMISSIONS.get(role)?.has(permission) ?? false;
}
