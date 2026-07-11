import React from 'react'
import { Routes, Route } from 'react-router-dom'
import InferencePage from './pages/InferencePage'

const App: React.FC = () => {
  return (
    <Routes>
      <Route path="*" element={<InferencePage />} />
    </Routes>
  )
}

export default App
