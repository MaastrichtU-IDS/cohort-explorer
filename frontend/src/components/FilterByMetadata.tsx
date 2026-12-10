import React from 'react';

const FilterByMetadata = ({label, options, onFiltersChange, metadata_id, searchResults = [], selectedValues}: any) => {
  // Use selectedValues directly from parent - no local state needed
  const currentSelection = selectedValues || new Set();

  const handleOptionChange = (option: string) => {
    const newSet = new Set(currentSelection);
    if (newSet.has(option)) {
      newSet.delete(option);
    } else {
      newSet.add(option);
    }
    onFiltersChange(newSet); // Callback to inform parent component about the change
  };

  // Function to count filtered vars based on filter type
  const countMatches = (filterType: string, item: string | null) => {
    return searchResults.filter((variable: any) => {
      if (filterType === 'categorical') {
        const catCount = variable.categories.length;
        if (item === 'Non-categorical') return catCount === 0;
        if (item === 'All categorical') return catCount > 0;
        if (item === '2 categories') return catCount === 2;
        if (item === '3 categories') return catCount === 3;
        if (item === '4+ categories') return catCount >= 4;
        return false;
      } else if (Array.isArray(variable[filterType])) {
        // A list field (e.g. a study's ICD-10 morbidity terms): matches when it holds the option.
        return variable[filterType].includes(item);
      } else {
        return variable[filterType] === item;
      }
    }).length;
  };

  return (
    <div className="w-full space-y-1">
      <FilterSectionHeader label={label} onClear={() => onFiltersChange(new Set())} />
      {options.map((option: any, index: number) => (
        <div key={index} className={`form-control text-left ${index > 0 && index % 2 === 0 ? 'mt-3' : ''}`}>
          <label className="label cursor-pointer p-0">
            <span className="label-text text-xs">
              {option} <span className="opacity-50">({countMatches(metadata_id, option)})</span>
            </span>
            <input
              type="checkbox"
              checked={currentSelection.has(option)}
              onChange={() => handleOptionChange(option)}
              className="checkbox checkbox-xs"
            />
          </label>
        </div>
      ))}
    </div>
  );
};

// A filter section's title with a small "clear" next to it.
export const FilterSectionHeader = ({label, onClear}: {label: string; onClear: () => void}) => (
  <div className="flex items-baseline gap-2">
    <h3 className="text-sm font-bold">{label}</h3>
    <button type="button" onClick={onClear}
            className="text-[10px] text-red-400 hover:text-red-600 hover:underline">
      clear
    </button>
  </div>
);

// The space between two filter sections: five lines, with a short rule on the second.
export const FilterSeparator = () => (
  <div aria-hidden="true" className="w-full" style={{ height: '6.25rem' }}>
    <hr className="w-10 mx-auto border-0 border-t border-base-content/20" style={{ marginTop: '1.875rem' }} />
  </div>
);

export default FilterByMetadata;
