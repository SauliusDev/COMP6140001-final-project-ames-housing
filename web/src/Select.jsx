// adapted from the Origin UI shadcn Select
import * as Select from '@radix-ui/react-select';
import { Check, ChevronDown, ChevronUp } from 'lucide-react';

export function Dropdown({ label, value, onChange, options, names = {}, className = '', id }) {
  const scroll = 'flex h-6 items-center justify-center text-muted-foreground';
  return (
    <Select.Root value={value} onValueChange={onChange}>
      <Select.Trigger
        id={id}
        aria-label={label}
        className={`group flex h-10 min-w-0 cursor-pointer items-center justify-between gap-3 rounded-md border border-border bg-background px-3 text-left text-sm hover:border-zinc-600 data-[state=open]:border-zinc-500 pointer-coarse:h-11 ${className}`}
      >
        <span className="truncate"><Select.Value /></span>
        <Select.Icon asChild>
          <ChevronDown
            size={16}
            className="shrink-0 text-muted-foreground transition-transform duration-200 ease-out group-data-[state=open]:rotate-180 motion-reduce:transition-none"
          />
        </Select.Icon>
      </Select.Trigger>
      <Select.Portal>
        <Select.Content
          position="popper"
          sideOffset={5}
          collisionPadding={10}
          className="z-50 max-h-[min(286px,var(--radix-select-content-available-height))] w-[var(--radix-select-trigger-width)] overflow-hidden rounded-lg border border-border bg-card shadow-xl shadow-black/40 pointer-coarse:max-h-[min(298px,var(--radix-select-content-available-height))]"
        >
          <Select.ScrollUpButton className={scroll}><ChevronUp size={15} /></Select.ScrollUpButton>
          <Select.Viewport className="p-1">
            {options.map((key) => (
              <Select.Item
                key={key}
                value={key}
                className="flex min-h-9 cursor-pointer items-center justify-between gap-2 rounded-sm px-2 py-2 text-sm outline-none data-[highlighted]:bg-muted data-[state=checked]:text-voltage pointer-coarse:min-h-11"
              >
                <Select.ItemText>{names[key] || key}</Select.ItemText>
                <Select.ItemIndicator><Check size={15} /></Select.ItemIndicator>
              </Select.Item>
            ))}
          </Select.Viewport>
          <Select.ScrollDownButton className={scroll}><ChevronDown size={15} /></Select.ScrollDownButton>
        </Select.Content>
      </Select.Portal>
    </Select.Root>
  );
}
