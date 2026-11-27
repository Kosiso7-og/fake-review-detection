
import { useEffect, useState } from 'react'
import { NavLink, Outlet } from 'react-router-dom'

import {
  ShieldCheck,
  LayoutDashboard,
  ScanText,
  FlaskConical,
  ChartNoAxesCombined,
  Database,
  Menu,
  X,
} from 'lucide-react'

import { api } from '../services/api'

const navigation = [
  {
    name: 'Dashboard',
    path: '/',
    icon: LayoutDashboard,
  },
  {
    name: 'Review Detector',
    path: '/detector',
    icon: ScanText,
  },
  {
    name: 'Experiment Lab',
    path: '/lab',
    icon: FlaskConical,
  },
  {
    name: 'Research Results',
    path: '/research',
    icon: ChartNoAxesCombined,
  },
  {
    name: 'Datasets',
    path: '/datasets',
    icon: Database,
  },
]

export default function Layout() {
  const [mobileOpen, setMobileOpen] = useState(false)
  const [health, setHealth] = useState('checking')

  useEffect(() => {
    api.getHealth()
      .then((data) => {
        setHealth(
          data.status === 'healthy' ? 'online' : 'offline'
        )
      })
      .catch(() => setHealth('offline'))
  }, [])

  return (
    <div className="min-h-screen bg-slate-50">

      {/* Mobile overlay */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/40 lg:hidden"
          onClick={() => setMobileOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`
          fixed inset-y-0 left-0 z-50
          flex w-64 flex-col bg-slate-900 text-white
          transition-transform duration-300
          lg:translate-x-0
          ${mobileOpen
            ? 'translate-x-0'
            : '-translate-x-full'}
        `}
      >

        {/* Branding */}
        <div className="border-b border-slate-800 p-6">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-blue-600 p-2.5">
              <ShieldCheck size={26} />
            </div>

            <div>
              <h1 className="text-xl font-bold">
                ReviewGuard
              </h1>

              <p className="text-xs text-slate-400">
                Research Platform
              </p>
            </div>
          </div>

          <button
            aria-label="Close navigation"
            onClick={() => setMobileOpen(false)}
            className="absolute right-3 top-3 lg:hidden"
          >
            <X size={20} />
          </button>
        </div>

        {/* Navigation */}
        <nav className="flex-1 space-y-2 px-4 py-6">

          <p className="mb-4 px-3 text-xs font-semibold
                        tracking-widest text-slate-500">
            WORKSPACE
          </p>

          {navigation.map((item) => {
            const Icon = item.icon

            return (
              <NavLink
                key={item.path}
                to={item.path}
                end={item.path === '/'}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) => `
                  flex items-center gap-3 rounded-lg
                  px-4 py-3 text-sm font-medium
                  transition-colors
                  ${isActive
                    ? 'bg-blue-600 text-white'
                    : 'text-slate-300 hover:bg-slate-800'}
                `}
              >
                <Icon size={19} />
                {item.name}
              </NavLink>
            )
          })}
        </nav>

        {/* Sidebar footer */}
        <div className="border-t border-slate-800 p-5">
          <p className="text-sm font-medium text-slate-200">
            Fisk University
          </p>

          <p className="mt-1 text-xs text-slate-400">
            Computer Science Capstone
          </p>

          <p className="mt-3 text-xs text-slate-500">
            Research Platform v1.0
          </p>
        </div>
      </aside>

      {/* Main workspace */}
      <div className="min-h-screen lg:ml-64">

        {/* Header */}
        <header className="sticky top-0 z-30 flex h-16
                           items-center justify-between
                           border-b border-slate-200
                           bg-white px-4 sm:px-8">

          <div className="flex items-center gap-3">

            <button
              aria-label="Open navigation"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg p-2 hover:bg-slate-100
                         lg:hidden"
            >
              <Menu size={22} />
            </button>

            <span className="text-sm font-medium
                             text-slate-500">
              Research Workspace
            </span>
          </div>

          <div className="flex items-center gap-2
                          rounded-full bg-slate-100
                          px-3 py-1.5">

            <span
              className={`h-2 w-2 rounded-full ${
                health === 'online'
                  ? 'bg-emerald-500'
                  : health === 'offline'
                    ? 'bg-red-500'
                    : 'bg-amber-500'
              }`}
            />

            <span className="text-xs font-medium
                             text-slate-600">
              {health === 'online'
                ? 'Backend Online'
                : health === 'offline'
                  ? 'Backend Offline'
                  : 'Connecting...'}
            </span>
          </div>
        </header>

        {/* Page content */}
        <main className="mx-auto max-w-[1600px]
                         p-4 sm:p-8">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
