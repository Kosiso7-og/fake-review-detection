
import {
  BrowserRouter,
  Routes,
  Route,
  Navigate,
} from 'react-router-dom'

import Layout from './components/Layout'

import Dashboard from './pages/Dashboard'
import ReviewDetector from './pages/ReviewDetector'
import ExperimentLab from './pages/ExperimentLab'
import ResearchResults from './pages/ResearchResults'
import Datasets from './pages/Datasets'


export default function App() {
  return (
    <BrowserRouter>
      <Routes>

        <Route element={<Layout />}>

          <Route
            index
            element={<Dashboard />}
          />

          <Route
            path="/detector"
            element={<ReviewDetector />}
          />

          <Route
            path="/lab"
            element={<ExperimentLab />}
          />

          <Route
            path="/research"
            element={<ResearchResults />}
          />

          <Route
            path="/datasets"
            element={<Datasets />}
          />

          <Route
            path="*"
            element={<Navigate to="/" replace />}
          />

        </Route>

      </Routes>
    </BrowserRouter>
  )
}
